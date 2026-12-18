"""POOL: spread Daikin API calls over several Daikin accounts.

This module is not part of upstream. A config entry with the ``pool_member``
option creates no devices or entities. It only lends its account's API rate
limit to the primary entry. The primary entry sends each API call through the
account that has the most calls left today, and fails over to the next account
on a rate limit.

Daikin resets the day counter at midnight. A stored day count from before the
last reset is stale: the account has not made a call since the reset, so its
real count is unknown (and most likely full). The pool treats a stale count as
unknown, so that the account gets the next call and its count is measured.
"""

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta
import logging
from typing import Any

import aiohttp
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryNotReady,
    OAuth2TokenRequestBaseError,
    OAuth2TokenRequestReauthError,
)
from homeassistant.helpers import config_entry_oauth2_flow, device_registry as dr
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from daikin_onecta.client import OnectaClient
from daikin_onecta.exceptions import OnectaAuthenticationError, OnectaRateLimitError
from daikin_onecta.rate_limit import RateLimit

from .const import CONF_POOL_MEMBER, DOMAIN

_LOGGER = logging.getLogger(__name__)

# How long to skip an account after a failure without a Retry-After value.
POOL_DEFAULT_BLOCK = timedelta(seconds=60)
POOL_TOKEN_ERROR_BLOCK = timedelta(minutes=5)
# Daikin resets the day counter at midnight UTC. Recorder history (Dec 2026)
# shows the reset between the last poll before 00:00 and the first poll after
# 00:00, every night. The margin keeps a day-exhausted account blocked until
# the reset has surely happened.
DAY_RESET_MARGIN = timedelta(minutes=5)
# The minute counter is only useful for this long after the response.
MINUTE_WINDOW = timedelta(seconds=60)

# Event fired once when no account can take calls any more.
EVENT_POOL_EXHAUSTED = f"{DOMAIN}_rate_limited"

BLOCK_STORE_KEY = f"{DOMAIN}.rate_limit_blocks"
BLOCK_STORE_VERSION = 1
BLOCK_STORE_DELAY = 5

_UNKNOWN = 1 << 30


def is_pool_member(config_entry: ConfigEntry) -> bool:
    """Return whether this entry only lends its rate limit to the pool."""
    return config_entry.options.get(CONF_POOL_MEMBER, False) is True


def last_day_reset(now: datetime | None = None) -> datetime:
    """Return the most recent Daikin day-counter reset (midnight UTC)."""
    now = now or dt_util.utcnow()
    return now.astimezone(dt_util.UTC).replace(
        hour=0, minute=0, second=0, microsecond=0
    )


def pool_registry(hass: HomeAssistant) -> dict[str, PoolAccount]:
    """Return the shared registry of pool member accounts, keyed by entry ID."""
    return hass.data.setdefault(DOMAIN, {}).setdefault("pool", {})


async def async_load_blocks(hass: HomeAssistant) -> None:
    """Load saved account blocks, so that they survive a restart."""
    data = hass.data.setdefault(DOMAIN, {})
    if "block_store" in data:
        return
    store: Store[dict[str, str]] = Store(hass, BLOCK_STORE_VERSION, BLOCK_STORE_KEY)
    data["block_store"] = store
    data["blocks"] = await store.async_load() or {}


def remove_pool_member_devices(hass: HomeAssistant, config_entry: ConfigEntry) -> None:
    """Remove devices that a pool member made before it joined the pool.

    A pool member makes no entities, so its old devices stay empty. The
    devices of the primary entry are separate registry entries and stay.
    """
    registry = dr.async_get(hass)
    for device in dr.async_entries_for_config_entry(registry, config_entry.entry_id):
        _LOGGER.info(
            "Removing device '%s' from Daikin pool member '%s'",
            device.name,
            config_entry.title,
        )
        registry.async_update_device(
            device.id, remove_config_entry_id=config_entry.entry_id
        )


class PoolAccount:
    """One Daikin account: its client, its block, and its count freshness."""

    def __init__(
        self, hass: HomeAssistant, config_entry: ConfigEntry, client: OnectaClient
    ) -> None:
        """Initialize the account."""
        self.hass = hass
        self.config_entry = config_entry
        self.client = client
        self._blocked_until: datetime | None = None
        saved = hass.data.get(DOMAIN, {}).get("blocks", {}).get(config_entry.entry_id)
        if saved:
            self._blocked_until = dt_util.parse_datetime(saved)
        self._seen_rate_limit: RateLimit = client.rate_limit
        self._counts_updated_at: datetime | None = None

    # --- counts -----------------------------------------------------------

    def note_response(self) -> None:
        """Record the time when the client got new rate-limit headers.

        The library replaces ``client.rate_limit`` with a new object on each
        response, so a changed object means fresh counts.
        """
        if self.client.rate_limit is not self._seen_rate_limit:
            self._seen_rate_limit = self.client.rate_limit
            self._counts_updated_at = dt_util.utcnow()

    @property
    def counts_updated_at(self) -> datetime | None:
        """Return when Daikin last reported this account's counts."""
        return self._counts_updated_at

    def day_count_stale(self, now: datetime | None = None) -> bool:
        """Return whether the day count is from before the last day reset.

        A count from the first minutes after midnight UTC is also stale,
        because Daikin can reset the counter a little after midnight.
        """
        if self._counts_updated_at is None:
            return True
        return self._counts_updated_at < last_day_reset(now) + DAY_RESET_MARGIN

    def minute_count_stale(self, now: datetime | None = None) -> bool:
        """Return whether the minute window of the last count has passed."""
        if self._counts_updated_at is None:
            return True
        return (now or dt_util.utcnow()) - self._counts_updated_at >= MINUTE_WINDOW

    @property
    def own_rate_limits(self) -> dict[str, int | None]:
        """Return the rate limits this account reported last (raw values)."""
        rate_limit = self.client.rate_limit
        return {
            "minute": rate_limit.minute_limit,
            "day": rate_limit.day_limit,
            "remaining_minutes": rate_limit.minute_remaining,
            "remaining_day": rate_limit.day_remaining,
            "retry_after": rate_limit.retry_after,
            "ratelimit_reset": rate_limit.reset,
        }

    def effective_remaining_day(self) -> int | None:
        """Return the day count, or the day limit when the count is stale."""
        limits = self.own_rate_limits
        if self.day_count_stale():
            return limits["day"]
        return limits["remaining_day"]

    def sort_key(self) -> tuple[int, int]:
        """Return the sort key: most calls left first, unknown counts first."""
        limits = self.own_rate_limits
        day = None if self.day_count_stale() else limits["remaining_day"]
        minute = None if self.minute_count_stale() else limits["remaining_minutes"]
        return (
            -(_UNKNOWN if day is None else day),
            -(_UNKNOWN if minute is None else minute),
        )

    # --- blocks -----------------------------------------------------------

    @property
    def blocked_until(self) -> datetime | None:
        """Return until when the pool skips this account."""
        return self._blocked_until

    def is_blocked(self) -> bool:
        """Return whether the pool skips this account now."""
        return (
            self._blocked_until is not None and dt_util.utcnow() < self._blocked_until
        )

    def block(
        self, seconds: float | None, default: timedelta = POOL_DEFAULT_BLOCK
    ) -> None:
        """Skip this account for the given time."""
        delay = timedelta(seconds=seconds) if seconds and seconds > 0 else default
        until = dt_util.utcnow() + delay
        if self._blocked_until is None or until > self._blocked_until:
            self._blocked_until = until
            self._save_block()

    def block_until(self, until: datetime) -> None:
        """Skip this account until the given time."""
        if self._blocked_until is None or until > self._blocked_until:
            self._blocked_until = until
            self._save_block()

    def clear_block(self) -> None:
        """Stop skipping this account."""
        if self._blocked_until is not None:
            self._blocked_until = None
            self._save_block()

    def block_if_exhausted(self) -> None:
        """Block this account when its last response shows no quota left.

        Daikin can accept a few calls after the counter shows 0, but it adds
        them to the next window. So the pool stops at 0 and does not wait for
        the 429. A day-exhausted account stays blocked until the next reset.
        """
        limits = self.own_rate_limits
        reset = limits["ratelimit_reset"]
        if limits["remaining_day"] == 0:
            self.block_until(last_day_reset() + timedelta(days=1) + DAY_RESET_MARGIN)
        elif limits["remaining_minutes"] == 0:
            self.block(reset if reset and reset <= 60 else None)

    def _save_block(self) -> None:
        """Write the block time of this account to storage."""
        data = self.hass.data.get(DOMAIN, {})
        store: Store | None = data.get("block_store")
        if store is None:
            return
        blocks: dict[str, str] = data.setdefault("blocks", {})
        if self._blocked_until is None:
            blocks.pop(self.config_entry.entry_id, None)
        else:
            blocks[self.config_entry.entry_id] = self._blocked_until.isoformat()
        store.async_delay_save(lambda: dict(blocks), BLOCK_STORE_DELAY)

    def status(self, primary: bool) -> dict[str, Any]:
        """Return the account state for diagnostics."""
        return {
            "entry_id": self.config_entry.entry_id,
            "title": self.config_entry.title,
            "primary": primary,
            "blocked_until": (
                self._blocked_until.isoformat() if self._blocked_until else None
            ),
            "counts_updated_at": (
                self._counts_updated_at.isoformat() if self._counts_updated_at else None
            ),
            "day_count_stale": self.day_count_stale(),
            "rate_limits": self.own_rate_limits,
        }


class AccountPool:
    """The primary account plus all registered pool member accounts."""

    def __init__(
        self,
        hass: HomeAssistant,
        primary: PoolAccount,
        members: Mapping[str, PoolAccount] | None = None,
    ) -> None:
        """Initialize the pool. ``members`` is the shared live registry."""
        self.hass = hass
        self.primary = primary
        self._members = members if members is not None else {}
        self._exhausted = False

    def accounts(self) -> list[PoolAccount]:
        """Return the primary account followed by all pool member accounts."""
        return [
            self.primary,
            *(
                account
                for account in self._members.values()
                if account is not self.primary
            ),
        ]

    def ordered_accounts(self) -> list[PoolAccount]:
        """Return the accounts that may take a call, best first.

        Blocked accounts are left out, because Daikin adds calls made while
        rate limited to the next window. The account with the most calls left
        today comes first. An unknown or stale count counts as most, so that
        the account gets measured. The primary wins a tie (stable sort).
        """
        return sorted(
            (account for account in self.accounts() if not account.is_blocked()),
            key=PoolAccount.sort_key,
        )

    @property
    def rate_limits(self) -> dict[str, int | None]:
        """Return rate limits summed over all accounts.

        Limits and remaining counts are added. A stale day count counts as the
        full day limit. retry_after and reset give the soonest value. With no
        pool members this is the primary's raw values.
        """
        accounts = self.accounts()
        if len(accounts) == 1:
            return self.primary.own_rate_limits
        all_limits = []
        for account in accounts:
            limits = dict(account.own_rate_limits)
            limits["remaining_day"] = account.effective_remaining_day()
            all_limits.append(limits)
        result: dict[str, int | None] = {}
        for key in ("minute", "day", "remaining_minutes", "remaining_day"):
            values = [
                value for limits in all_limits if (value := limits[key]) is not None
            ]
            result[key] = sum(values) if values else None
        for key in ("retry_after", "ratelimit_reset"):
            values = [
                value for limits in all_limits if (value := limits[key]) is not None
            ]
            result[key] = min(values) if values else None
        return result

    @property
    def status(self) -> list[dict[str, Any]]:
        """Return per-account state for diagnostics."""
        return [account.status(account is self.primary) for account in self.accounts()]

    def _rate_error(self) -> OnectaRateLimitError:
        """Return a local rate-limit error for when every account is blocked."""
        now = dt_util.utcnow()
        ends = [
            account.blocked_until
            for account in self.accounts()
            if account.blocked_until is not None and account.blocked_until > now
        ]
        retry_after = (
            max(1, int((min(ends) - now).total_seconds()))
            if ends
            else int(POOL_DEFAULT_BLOCK.total_seconds())
        )
        limits = self.rate_limits
        rate_limit = RateLimit(
            minute_limit=limits["minute"],
            day_limit=limits["day"],
            minute_remaining=limits["remaining_minutes"],
            day_remaining=limits["remaining_day"],
            retry_after=retry_after,
            reset=retry_after,
        )
        return OnectaRateLimitError(rate_limit, method="POOL", path="(no call sent)")

    def _set_exhausted(self, exhausted: bool, retry_after: int | None = None) -> None:
        """Fire an event when the pool becomes exhausted."""
        if exhausted and not self._exhausted:
            until = dt_util.utcnow() + timedelta(seconds=retry_after or 0)
            _LOGGER.warning(
                "All Daikin accounts are rate limited until %s, no calls are sent",
                until.isoformat(),
            )
            self.hass.bus.async_fire(
                EVENT_POOL_EXHAUSTED,
                {
                    "entry_id": self.primary.config_entry.entry_id,
                    "accounts": len(self.accounts()),
                    "retry_after": retry_after,
                    "until": until.isoformat(),
                },
            )
        self._exhausted = exhausted

    def _exhausted_error(self) -> OnectaRateLimitError:
        """Mark the pool exhausted and return the error to raise."""
        err = self._rate_error()
        self._set_exhausted(True, err.retry_after)
        return err

    async def call(self, call: Callable[[OnectaClient], Awaitable[Any]]) -> Any:
        """Run one API call on the best account and fail over on a rate limit.

        The caller must hold the coordinator's cloud lock. A rate-limit error
        or a token failure on a pool member moves the call to the next
        account. Errors of the primary account that are not about the rate
        limit are raised as before, so upstream behavior (reauth,
        UpdateFailed) stays.
        """
        if len(self.accounts()) == 1:
            # No members: exactly upstream behavior. Upstream sends a user
            # command even during a rate-limit backoff, so no local block.
            try:
                return await call(self.primary.client)
            finally:
                self.primary.note_response()
        accounts = self.ordered_accounts()
        if not accounts:
            raise self._exhausted_error()
        last_rate_error: OnectaRateLimitError | None = None
        for account in accounts:
            is_primary = account is self.primary
            try:
                result = await call(account.client)
            except OnectaRateLimitError as err:
                account.note_response()
                account.block(err.retry_after)
                last_rate_error = err
                if len(accounts) > 1:
                    _LOGGER.info(
                        "Daikin account '%s' is rate limited (retry after %s s), trying next account",
                        account.config_entry.title,
                        err.retry_after,
                    )
                continue
            except OnectaAuthenticationError, OAuth2TokenRequestReauthError:
                account.note_response()
                if is_primary:
                    raise
                _LOGGER.warning(
                    "Daikin pool account '%s' needs reauthentication",
                    account.config_entry.title,
                )
                account.block(None, POOL_TOKEN_ERROR_BLOCK)
                account.config_entry.async_start_reauth(self.hass)
                continue
            except (OAuth2TokenRequestBaseError, aiohttp.ClientError) as err:
                if is_primary:
                    raise
                _LOGGER.warning(
                    "Daikin pool account '%s' could not refresh its token: %s",
                    account.config_entry.title,
                    err,
                )
                account.block(None, POOL_TOKEN_ERROR_BLOCK)
                continue
            except Exception:
                account.note_response()
                raise
            account.note_response()
            account.clear_block()
            account.block_if_exhausted()
            self._set_exhausted(False)
            if len(accounts) > 1:
                _LOGGER.debug(
                    "Daikin call served by account '%s'", account.config_entry.title
                )
            return result
        if last_rate_error is None:
            # Every account failed on its token. Report it as a rate limit,
            # so that the caller waits.
            raise self._exhausted_error()
        if not self.ordered_accounts():
            self._set_exhausted(True, self._rate_error().retry_after)
        raise last_rate_error


async def async_setup_pool_member(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    implementation: config_entry_oauth2_flow.AbstractOAuth2BaseImplementation,
) -> None:
    """Set up an entry that only lends its account to the pool.

    No coordinator, no devices, no platforms. The token is checked once, so
    that a broken account shows up as a failed entry and not only in the log.
    """
    session = config_entry_oauth2_flow.OAuth2Session(hass, config_entry, implementation)

    async def async_get_access_token() -> str:
        await session.async_ensure_token_valid()
        return str(session.token["access_token"])

    try:
        await session.async_ensure_token_valid()
    except OAuth2TokenRequestReauthError as err:
        raise ConfigEntryAuthFailed from err
    except (OAuth2TokenRequestBaseError, aiohttp.ClientError) as err:
        raise ConfigEntryNotReady from err

    client = OnectaClient(async_get_clientsession(hass), async_get_access_token)
    pool_registry(hass)[config_entry.entry_id] = PoolAccount(hass, config_entry, client)
    remove_pool_member_devices(hass, config_entry)
    config_entry.runtime_data = None
    _LOGGER.info("Daikin entry '%s' set up as API pool member", config_entry.title)


def unload_pool_member(hass: HomeAssistant, config_entry: ConfigEntry) -> None:
    """Remove a pool member account from the pool."""
    pool_registry(hass).pop(config_entry.entry_id, None)
