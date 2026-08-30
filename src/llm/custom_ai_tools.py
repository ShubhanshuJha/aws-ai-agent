from langchain_core.tools import tool
from langchain_community.agent_toolkits.load_tools import load_tools
import numexpr
from datetime import datetime
import pytz

from config_generator import get_value
from logger import get_logger, Logger


logger: Logger = get_logger("Custom Tools")


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression, e.g. "2 + 2" or "3**2". Use standard Python math syntax (** for power, not ^)."""
    try:
        result = numexpr.evaluate(expression).item()
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool
def current_datetime(region: str = 'Asia/Kolkata') -> str:
    """Get the current date and time for a given region.
    Returns:
        The current date and time in that region as MM/DD/YYYY HH:MM AM/PM.
    """
    try:
        tz = pytz.timezone(region)
        return datetime.now(tz).strftime("%m/%d/%Y %I:%M %p")
    except pytz.exceptions.UnknownTimeZoneError:
        return f"Error: '{region}' is not a recognized timezone. Use an IANA name like 'Asia/Kolkata' or 'America/New_York'."
    except Exception as e:
        return f"Error retrieving datetime for region {region!r}: {e}"


# =====================================================================
# AWS tools -- read-only. Every call here needs nothing beyond the
# matching dms:Describe* IAM permission; nothing in this section starts,
# stops, or modifies a replication task.
# =====================================================================

# Task states DMS can report, used to validate the `status` filter before
# spending an API call on a typo. See ReplicationTask.Status in the DMS API.
_DMS_TASK_STATUSES = (
    "creating", "running", "stopped", "stopping", "failed", "starting",
    "ready", "modifying", "testing", "deleting", "moving", "failed-move",
)


def _format_ts(value):
    """Render a boto3 datetime as UTC, or '-' when the field is absent."""
    if not value:
        return "-"
    try:
        return value.astimezone(pytz.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return str(value)


def _arn_tail(arn):
    """Last colon-separated segment of an ARN -- the readable identifier."""
    return arn.rsplit(":", 1)[-1] if arn else "-"


def _format_dms_task(task):
    """Condense one DescribeReplicationTasks entry into a few readable lines.

    Deliberately lossy: the raw API entry carries table mappings and task
    settings blobs that would swamp the model's context without helping it
    answer "what is running and is it healthy".
    """
    stats = task.get("ReplicationTaskStats") or {}
    lines = [
        "- {id} | status={status} | type={mtype} | instance={inst}".format(
            id=task.get("ReplicationTaskIdentifier", "<unnamed>"),
            status=task.get("Status", "unknown"),
            mtype=task.get("MigrationType", "-"),
            inst=_arn_tail(task.get("ReplicationInstanceArn")),
        )
    ]

    if stats:
        lines.append(
            "    full-load {pct}% | tables loaded={loaded} loading={loading} "
            "queued={queued} errored={errored}".format(
                pct=stats.get("FullLoadProgressPercent", 0),
                loaded=stats.get("TablesLoaded", 0),
                loading=stats.get("TablesLoading", 0),
                queued=stats.get("TablesQueued", 0),
                errored=stats.get("TablesErrored", 0),
            )
        )

    lines.append(
        "    started={start} | created={created}".format(
            start=_format_ts(task.get("ReplicationTaskStartDate")),
            created=_format_ts(task.get("ReplicationTaskCreationDate")),
        )
    )

    # Only surfaced when present -- these are the fields someone asking about
    # a stopped or failed task actually wants.
    if task.get("StopReason"):
        lines.append(f"    stop reason: {task['StopReason']}")
    if task.get("LastFailureMessage"):
        lines.append(f"    last failure: {task['LastFailureMessage']}")

    return "\n".join(lines)


@tool
def list_dms_tasks(
    region: str = "",
    status: str = "",
    name_contains: str = "",
    replication_instance: str = "",
    max_results: int = 0,
) -> str:
    """List AWS DMS (Database Migration Service) replication tasks and their health.

    Use this to answer questions about database migration or replication tasks:
    which ones exist, which are running/stopped/failed, how far a full load has
    got, how many tables errored, and why a task stopped or failed.

    Args:
        region: AWS region such as 'ap-south-1'. Leave empty to use the
            configured default region.
        status: Only return tasks in this state, e.g. 'running', 'stopped',
            'failed'. Leave empty for all states.
        name_contains: Only return tasks whose identifier contains this text
            (case-insensitive). Leave empty for all tasks.
        replication_instance: Only return tasks on the replication instance
            with this identifier or ARN. Leave empty for all instances.
        max_results: Maximum tasks to return. Leave as 0 for the configured
            default.

    Returns:
        A per-task summary with status, migration type, full-load progress,
        table counts, and any stop reason or failure message.
    """
    try:
        import boto3
        from botocore.exceptions import (
            BotoCoreError,
            ClientError,
            NoCredentialsError,
            NoRegionError,
        )
    except ImportError:
        return (
            "Error: the 'boto3' package is required for AWS tools but is not installed. "
            "Install it with `pip install boto3`."
        )

    status = status.strip().lower()
    if status and status not in _DMS_TASK_STATUSES:
        return (
            f"Error: '{status}' is not a DMS task status. "
            f"Valid values are: {', '.join(_DMS_TASK_STATUSES)}."
        )

    region = region.strip() or get_value("tools.dms.default_region", default="") or None
    limit = max_results if max_results > 0 else get_value("tools.dms.max_results", default=25)

    # Server-side filters DMS actually supports. Status is not one of them,
    # so it is applied client-side further down.
    filters = []
    if replication_instance:
        filters.append({"Name": "replication-instance-arn", "Values": [replication_instance]})

    try:
        client = boto3.client("dms", region_name=region) if region else boto3.client("dms")
        resolved_region = client.meta.region_name

        tasks = []
        # WithoutSettings drops the table-mapping and task-settings JSON blobs,
        # which are large, unhelpful here, and can contain connection details.
        paginator = client.get_paginator("describe_replication_tasks")
        for page in paginator.paginate(
            Filters=filters,
            WithoutSettings=True,
            PaginationConfig={"PageSize": 100},
        ):
            for task in page.get("ReplicationTasks", []):
                if status and task.get("Status", "").lower() != status:
                    continue
                if name_contains and name_contains.lower() not in task.get(
                    "ReplicationTaskIdentifier", ""
                ).lower():
                    continue
                tasks.append(task)
            # Stop paginating once there is enough to satisfy the limit --
            # an account with hundreds of tasks should not cost extra calls.
            if len(tasks) > limit:
                break

    except NoRegionError:
        return (
            "Error: no AWS region configured. Pass one explicitly (e.g. 'ap-south-1'), "
            "set tools.dms.default_region in the config, or set AWS_DEFAULT_REGION."
        )
    except NoCredentialsError:
        return (
            "Error: no AWS credentials found. Configure them via `aws configure`, "
            "environment variables, or an attached IAM role."
        )
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "ClientError")
        if code in ("AccessDeniedException", "AccessDeniedFault", "UnauthorizedOperation"):
            return (
                "Error: access denied. Listing DMS tasks requires the "
                "'dms:DescribeReplicationTasks' IAM permission."
            )
        return f"Error calling AWS DMS ({code}): {e.response.get('Error', {}).get('Message', e)}"
    except BotoCoreError as e:
        return f"Error connecting to AWS DMS: {e}"

    applied = []
    if status:
        applied.append(f"status='{status}'")
    if name_contains:
        applied.append(f"name contains '{name_contains}'")
    if replication_instance:
        applied.append(f"instance '{replication_instance}'")
    filter_note = f" matching {', '.join(applied)}" if applied else ""

    if not tasks:
        return f"No DMS replication tasks found in {resolved_region}{filter_note}."

    truncated = len(tasks) > limit
    shown = tasks[:limit]

    tally = {}
    for task in shown:
        state = task.get("Status", "unknown")
        tally[state] = tally.get(state, 0) + 1
    tally_note = ", ".join(f"{count} {state}" for state, count in sorted(tally.items()))

    header = (
        f"{len(shown)} DMS replication task(s) in {resolved_region}{filter_note} "
        f"({tally_note}):"
    )
    body = "\n".join(_format_dms_task(task) for task in shown)

    if truncated:
        body += (
            f"\n\n(Showing the first {limit} matches; there are more. "
            "Narrow the search with status/name_contains, or raise max_results.)"
        )
    return f"{header}\n{body}"


# =====================================================================
# Registry -- what the agent actually gets handed.
# =====================================================================

# Config name (as it appears under tools.enabled) -> the @tool object.
# The config uses its own short names, which do not all match the function
# names, so the mapping is explicit rather than derived.
CUSTOM_TOOL_REGISTRY = {
    "calculator": calculator,
    "curr_datetime": current_datetime,
    "dms_tasks": list_dms_tasks,
}


def get_custom_tools(config_path=None, enabled_only=True):
    """Return the custom @tool objects to hand to the agent.

    Only tools named under `tools.enabled` in the config are returned, so one
    can be switched off without touching code. Entries in that list which are
    not custom tools (wikipedia, ddg-search, ...) are ignored here -- those
    are built by load_tools() instead.

    Args:
        config_path: Alternate config file; defaults to the usual one.
        enabled_only: False returns every custom tool, ignoring the config.

    Returns:
        A list of @tool objects, in the order the config lists them.
    """
    if not enabled_only:
        return list(CUSTOM_TOOL_REGISTRY.values())

    enabled = get_value("tools.enabled", default=[], path=config_path) or []

    tools, seen = [], set()
    for name in enabled:
        if name in CUSTOM_TOOL_REGISTRY and name not in seen:
            seen.add(name)
            tools.append(CUSTOM_TOOL_REGISTRY[name])

    if not tools:
        logger.warning(
            "No custom tools enabled -- none of %s appear under tools.enabled",
            ", ".join(CUSTOM_TOOL_REGISTRY),
        )
    else:
        logger.info("(*) Custom tools enabled: %s", ", ".join(sorted(seen)))

    # Registered but switched off: worth surfacing, since the usual cause is
    # a name typo'd in the config rather than a deliberate opt-out.
    for name in sorted(set(CUSTOM_TOOL_REGISTRY) - seen):
        logger.info("Custom tool '%s' is registered but not in tools.enabled", name)

    return tools
