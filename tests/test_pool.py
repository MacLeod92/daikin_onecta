"""Tests for the multi-account API pool (local fork feature, not upstream)."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from daikin_onecta.exceptions import OnectaAuthenticationError, OnectaRateLimitError
from daikin_onecta.rate_limit import RateLimit
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.util import dt as dt_util
import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.daikin_onecta.const import DOMAIN
from custom_components.daikin_onecta.pool import (
    EVENT_POOL_EXHAUSTED,
    AccountPool,
    PoolAccount,
    async_load_blocks,
    last_day_reset,
    pool_registry,
    remove_pool_member_devices,
)

NOON = datetime(2026, 12, 16, 12, 0, tzinfo=dt_util.UTC)


class FakeClient:
    """A client whose responses set rate-limit headers like the library."""

    def __init__(self, name: str, day: int | None) -> None:
        """Initialize with a day count that each call lowers by one."""
        self.name = name
        self.day = day
        self.error: Exception | None = None
        self.calls = 0
        self.rate_limit = RateLimit()

    async def get_gateway_devices(self) -> list[str]:
        """Answer one call."""
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.day is not None:
            self.day -= 1
        self.rate_limit = RateLimit(
            minute_limit=20, day_limit=200, minute_remaining=19, day_remaining=self.day
        )
        return [self.name]


def _account(hass: HomeAssistant, name: str, day: int | None) -> PoolAccount:
    entry = MagicMock()
    entry.entry_id = name
    entry.title = name
    return PoolAccount(hass, entry, FakeClient(name, day))


def _pool(
    hass: HomeAssistant, primary_day: int | None, member_day: int | None
) -> tuple[AccountPool, PoolAccount, PoolAccount]:
    primary = _account(hass, "primary", primary_day)
    member = _account(hass, "member", member_day)
    return AccountPool(hass, primary, {"member": member}), primary, member


async def _call(pool: AccountPool) -> str:
    result = await pool.call(lambda client: client.get_gateway_devices())
    return result[0]


def _rate_error(retry_after: int = 30) -> OnectaRateLimitError:
    return OnectaRateLimitError(
        RateLimit(minute_remaining=0, day_remaining=0, retry_after=retry_after),
        method="GET",
        path="/x",
    )


async def test_no_members_uses_primary(hass: HomeAssistant) -> None:
    """Without members the pool behaves like upstream."""
    primary = _account(hass, "primary", 150)
    pool = AccountPool(hass, primary, {})
    assert await _call(pool) == "primary"
    assert pool.rate_limits == primary.own_rate_limits


async def test_unknown_counts_measured_then_most_remaining_wins(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """Each account is measured once, then the one with most calls left serves."""
    freezer.move_to(NOON)
    pool, _primary, member = _pool(hass, 51, 121)
    # Both unknown: the primary wins the tie, then the member is measured.
    assert await _call(pool) == "primary"
    assert await _call(pool) == "member"
    # Now known: member 120 vs primary 50.
    assert await _call(pool) == "member"
    member.client.day = 11
    assert await _call(pool) == "member"  # shows 10 now
    assert await _call(pool) == "primary"


async def test_counts_level_out(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """Over many calls the two accounts end within one call of each other."""
    freezer.move_to(NOON)
    pool, primary, member = _pool(hass, 200, 150)
    for _ in range(80):
        await _call(pool)
        freezer.tick(timedelta(minutes=5))
    assert abs(primary.client.day - member.client.day) <= 1


async def test_stale_day_count_is_unknown_after_reset(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A count from before midnight UTC is stale, so the account is measured."""
    freezer.move_to(NOON - timedelta(days=1))
    pool, primary, member = _pool(hass, 120, 190)
    await _call(pool)  # primary measured: 119
    await _call(pool)  # member measured: 189
    assert not primary.day_count_stale()

    # Daikin resets at midnight. The member makes the first call of the day.
    freezer.move_to(NOON.replace(hour=0, minute=20))
    member.client.day = 201
    primary.client.day = 201
    assert primary.day_count_stale()
    assert member.day_count_stale()
    # Without the stale rule the member (189) would beat the primary (119)
    # all morning. Both are stale, so the primary is measured first.
    assert await _call(pool) == "primary"
    assert not primary.day_count_stale()
    assert await _call(pool) == "member"
    # Both fresh at about 200: they now alternate.
    served = {await _call(pool) for _ in range(4)}
    assert served == {"primary", "member"}


async def test_count_just_after_midnight_is_stale(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A count taken before Daikin resets, just after midnight, is stale."""
    freezer.move_to(NOON - timedelta(days=1))
    pool, primary, member = _pool(hass, 120, 190)
    await _call(pool)
    await _call(pool)

    # 00:00:30: Daikin has not reset yet, the primary still shows yesterday.
    freezer.move_to(NOON.replace(hour=0, minute=0, second=30))
    assert await _call(pool) == "primary"
    assert primary.day_count_stale()
    assert pool.rate_limits["remaining_day"] == 400

    # After the margin the old count is still stale, so it is measured again.
    freezer.move_to(NOON.replace(hour=0, minute=10))
    primary.client.day = 201
    member.client.day = 201
    assert primary.day_count_stale()
    assert await _call(pool) == "primary"
    assert not primary.day_count_stale()


async def test_rate_limits_count_stale_day_as_full(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """The summed day count uses the day limit for a stale account."""
    freezer.move_to(NOON - timedelta(days=1))
    pool, _primary, _member = _pool(hass, 111, 191)
    await _call(pool)
    await _call(pool)
    assert pool.rate_limits["remaining_day"] == 110 + 190

    freezer.move_to(NOON)
    assert pool.rate_limits["remaining_day"] == 400
    status = {s["title"]: s for s in pool.status}
    assert status["primary"]["day_count_stale"] is True
    assert status["primary"]["rate_limits"]["remaining_day"] == 110
    assert status["primary"]["counts_updated_at"] is not None


async def test_fails_over_on_rate_limit(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A 429 on one account moves the call to the next and blocks the first."""
    freezer.move_to(NOON)
    pool, _primary, member = _pool(hass, 100, None)
    assert await _call(pool) == "primary"  # measure the primary; member unknown
    member.client.error = _rate_error(60)
    assert await _call(pool) == "primary"
    assert member.is_blocked()

    member.client.error = None
    assert await _call(pool) == "primary"  # still blocked
    freezer.tick(timedelta(seconds=61))
    assert await _call(pool) == "member"


async def test_all_rate_limited_raises_and_fires_event(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """When every account is rate limited the caller gets the error once."""
    freezer.move_to(NOON)
    events = []
    hass.bus.async_listen(EVENT_POOL_EXHAUSTED, events.append)
    pool, primary, member = _pool(hass, 100, 100)
    primary.client.error = _rate_error(30)
    member.client.error = _rate_error(90)
    with pytest.raises(OnectaRateLimitError):
        await _call(pool)
    # Nothing is sent while both are blocked.
    with pytest.raises(OnectaRateLimitError) as err:
        await _call(pool)
    assert err.value.method == "POOL"
    assert 1 <= err.value.retry_after <= 30
    assert primary.client.calls == member.client.calls == 1
    await hass.async_block_till_done()
    assert len(events) == 1


async def test_day_exhausted_blocks_until_reset(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """An account that reaches 0 today is skipped until after midnight UTC."""
    freezer.move_to(NOON)
    pool, primary, _member = _pool(hass, 1, None)
    primary.client.rate_limit = RateLimit()
    assert await _call(pool) == "primary"  # now 0
    assert primary.is_blocked()
    assert primary.blocked_until == last_day_reset() + timedelta(days=1, minutes=5)
    assert await _call(pool) == "member"


async def test_member_auth_error_starts_reauth(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A member's auth failure blocks it, starts reauth, and the primary serves."""
    freezer.move_to(NOON)
    pool, _primary, member = _pool(hass, 100, None)
    assert await _call(pool) == "primary"  # measure the primary; member unknown
    member.client.error = OnectaAuthenticationError(401, method="GET", path="/x")
    assert await _call(pool) == "primary"
    assert member.is_blocked()
    member.config_entry.async_start_reauth.assert_called_once()


async def test_primary_auth_error_is_raised(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """The primary's auth failure reaches the coordinator as upstream expects."""
    freezer.move_to(NOON)
    pool, primary, _member = _pool(hass, None, 10)
    primary.client.error = OnectaAuthenticationError(401, method="GET", path="/x")
    with pytest.raises(OnectaAuthenticationError):
        await _call(pool)


async def test_block_survives_restart(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A saved block is loaded by a new account object for the same entry."""
    freezer.move_to(NOON)
    await async_load_blocks(hass)
    account = _account(hass, "primary", 10)
    account.block(600)
    again = _account(hass, "primary", 10)
    assert again.blocked_until == account.blocked_until
    again.clear_block()
    assert hass.data[DOMAIN]["blocks"] == {}


async def test_remove_pool_member_devices(hass: HomeAssistant) -> None:
    """A pool member's old devices are removed from the registry."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    registry = dr.async_get(hass)
    registry.async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(DOMAIN, "gw")}
    )
    remove_pool_member_devices(hass, entry)
    assert dr.async_entries_for_config_entry(registry, entry.entry_id) == []


async def test_member_entry_setup_and_unload(
    hass: HomeAssistant, config_entry: MockConfigEntry, mock_onecta_client
) -> None:
    """A pool member entry loads without a coordinator and joins the pool."""
    hass.config_entries.async_update_entry(config_entry, options={"pool_member": True})
    with patch(
        "homeassistant.helpers.config_entry_oauth2_flow."
        "async_get_config_entry_implementation",
        return_value=MagicMock(),
    ):
        assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    assert config_entry.runtime_data is None
    assert config_entry.entry_id in pool_registry(hass)
    mock_onecta_client.get_gateway_devices.assert_not_called()

    await hass.config_entries.async_unload(config_entry.entry_id)
    assert config_entry.entry_id not in pool_registry(hass)
