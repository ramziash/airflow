# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, ClassVar

import attrs

from airflow.sdk.bases.timetable import BaseTimetable
from airflow.sdk.definitions.asset import Asset, AssetAll, AssetBooleanCondition, BaseAsset
from airflow.sdk.definitions.partition_mappers.identity import IdentityMapper
from airflow.sdk.exceptions import AirflowTimetableInvalid

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    from airflow.sdk.definitions.partition_mappers.base import PartitionMapper


def _get_default_batch_asset_events(timetable: AssetTriggeredTimetable) -> bool:
    from airflow.sdk.configuration import conf

    return (
        conf.getboolean("scheduler", "batch_asset_events", fallback=False)
        or timetable.get_batching_requirement() is not None
    )


@attrs.define
class AssetTriggeredTimetable(BaseTimetable):
    """
    Schedule a Dag when its asset condition is satisfied.

    :param assets: The asset expression that triggers the Dag.
    :param batch_asset_events: Consume queued events together in one Dag run. Defaults
        to ``[scheduler] batch_asset_events``, which is false, except that conditions
        combining multiple assets with ``&`` and ``RollupMapper`` partition mappers always
        default to batching. Passing ``False`` explicitly for those is rejected.
    """

    asset_triggered = True
    asset_condition: BaseAsset = attrs.field(alias="assets")
    batch_asset_events: bool = attrs.field(
        default=attrs.Factory(_get_default_batch_asset_events, takes_self=True), kw_only=True
    )

    def get_batching_requirement(self) -> str | None:
        """Return why this timetable cannot run without event batching, or ``None``."""
        if self.asset_condition.requires_batching:
            return "Asset AND conditions require batch_asset_events=True"
        return None

    def validate(self) -> None:
        if not self.batch_asset_events and (reason := self.get_batching_requirement()):
            raise AirflowTimetableInvalid(reason)


@attrs.define(frozen=True, kw_only=True)
class PartitionFreshness:
    """
    Accept the latest partition of an asset that is at most ``max_age`` older than the Dag run's partition.

    Use with :class:`PartitionedAssetTimetable` for an asset produced on a slower cadence
    than the other assets, e.g. a weekly or monthly snapshot feeding a daily Dag. Instead
    of matching the Dag run's partition key exactly, the asset is satisfied by its
    latest event whose producing Dag run has a ``partition_date`` within
    ``[partition_date - max_age, partition_date]`` of the Dag run being created. The
    window follows the Dag run's partition date, not the wall clock, so re-running an
    old partition looks for snapshots that were fresh at that date.

    :param max_age: How much older than the Dag run's partition date a partition may be.
    :param on_missing: What to do when no partition is recent enough: ``"fire"`` (default)
        creates the Dag run without this asset, ``"wait"`` holds the Dag run until a recent
        enough partition arrives, and ``"fire_after_timeout"`` waits up to ``timeout``
        after the last event for the Dag run's partition arrived, then fires without it.
    :param timeout: How long ``"fire_after_timeout"`` waits. Required for that mode only.
    """

    ON_MISSING_VALUES: ClassVar[tuple[str, ...]] = ("fire", "wait", "fire_after_timeout")

    max_age: timedelta
    on_missing: str = "fire"
    timeout: timedelta | None = None

    def __attrs_post_init__(self) -> None:
        if not isinstance(self.max_age, timedelta) or self.max_age < timedelta(0):
            raise ValueError(f"max_age must be a non-negative timedelta, got {self.max_age!r}")
        if self.on_missing not in self.ON_MISSING_VALUES:
            raise ValueError(f"on_missing must be one of {self.ON_MISSING_VALUES!r}, got {self.on_missing!r}")
        if self.on_missing == "fire_after_timeout":
            if not isinstance(self.timeout, timedelta) or self.timeout <= timedelta(0):
                raise ValueError(
                    f"on_missing='fire_after_timeout' requires a positive timedelta timeout, "
                    f"got {self.timeout!r}"
                )
        elif self.timeout is not None:
            raise ValueError(
                f"timeout is only used with on_missing='fire_after_timeout', got {self.timeout!r}"
            )


def _iter_condition_assets(condition: BaseAsset) -> Iterator[Asset]:
    if isinstance(condition, Asset):
        yield condition
    elif isinstance(condition, AssetBooleanCondition):
        for obj in condition.objects:
            yield from _iter_condition_assets(obj)


@attrs.define
class PartitionedAssetTimetable(AssetTriggeredTimetable):
    """
    Asset-driven timetable that listens for partitioned assets.

    :param partition_freshness: Per-asset :class:`PartitionFreshness` for assets matched
        by partition date range instead of exact partition key. Events of these assets
        never create Dag runs on their own, and their partition mappers are not used.
    """

    partition_mapper_config: dict[BaseAsset, PartitionMapper] = attrs.field(factory=dict)
    default_partition_mapper: PartitionMapper = IdentityMapper()
    partition_freshness: dict[Asset, PartitionFreshness] = attrs.field(factory=dict, kw_only=True)

    # The factory needs the partition mappers to be initialized first.
    batch_asset_events: bool = attrs.field(
        default=attrs.Factory(_get_default_batch_asset_events, takes_self=True), kw_only=True
    )

    def get_batching_requirement(self) -> str | None:
        if any(
            mapper.is_rollup
            for mapper in (self.default_partition_mapper, *self.partition_mapper_config.values())
        ):
            return "Partition rollups require batch_asset_events=True"
        return super().get_batching_requirement()

    def validate(self) -> None:
        super().validate()
        if not self.partition_freshness:
            return
        condition_assets = set(_iter_condition_assets(self.asset_condition))
        for asset, freshness in self.partition_freshness.items():
            if not isinstance(asset, Asset):
                raise AirflowTimetableInvalid(
                    f"partition_freshness keys must be Asset instances, got {type(asset).__name__}"
                )
            if not isinstance(freshness, PartitionFreshness):
                raise AirflowTimetableInvalid(
                    f"partition_freshness values must be PartitionFreshness, got {type(freshness).__name__}"
                )
            if asset not in condition_assets:
                raise AirflowTimetableInvalid(
                    f"partition_freshness asset {asset.name!r} is not part of the timetable's assets"
                )
            if asset in self.partition_mapper_config:
                raise AirflowTimetableInvalid(
                    f"Asset {asset.name!r} is in both partition_freshness and partition_mapper_config; "
                    "partition mappers are not used for partition_freshness assets"
                )
        if condition_assets.issubset(self.partition_freshness):
            raise AirflowTimetableInvalid(
                "At least one asset must not be in partition_freshness; "
                "partition_freshness assets cannot create Dag runs on their own"
            )


class PartitionedAtRuntime(BaseTimetable):
    """Marker timetable indicating that partition key(s) are determined at runtime."""

    can_be_scheduled = False
    partitioned_at_runtime = True


def _coerce_assets(o: Collection[Asset] | BaseAsset) -> BaseAsset:
    if isinstance(o, BaseAsset):
        return o
    return AssetAll(*o)


@attrs.define(kw_only=True)
class AssetOrTimeSchedule(AssetTriggeredTimetable):
    """
    Combine time-based scheduling with event-based scheduling.

    :param assets: An asset of list of assets, in the same format as
        ``DAG(schedule=...)`` when using event-driven scheduling. This is used
        to evaluate event-based scheduling.
    :param timetable: A timetable instance to evaluate time-based scheduling.
    """

    asset_condition: BaseAsset = attrs.field(alias="assets", converter=_coerce_assets)
    timetable: BaseTimetable

    batch_asset_events: bool = attrs.field(
        default=attrs.Factory(_get_default_batch_asset_events, takes_self=True), kw_only=True
    )

    def __attrs_post_init__(self) -> None:
        self.active_runs_limit = self.timetable.active_runs_limit
        self.can_be_scheduled = self.timetable.can_be_scheduled


@attrs.define(kw_only=True)
class AssetAndTimeSchedule(BaseTimetable):
    """
    Combine time-based scheduling with asset conditions.

    :param assets: An asset or list of assets, in the same format as
        ``DAG(schedule=...)`` when using event-driven scheduling. This is used
        to evaluate whether a scheduled run can be created.
    :param timetable: A timetable instance to evaluate time-based scheduling.
    """

    asset_gated = True
    asset_condition: BaseAsset = attrs.field(alias="assets", converter=_coerce_assets)
    timetable: BaseTimetable

    @property
    def active_runs_limit(self) -> int | None:  # type: ignore[override]
        return self.timetable.active_runs_limit

    @property
    def can_be_scheduled(self) -> bool:  # type: ignore[override]
        return self.timetable.can_be_scheduled
