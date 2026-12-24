#!/usr/bin/env python3
"""Validate rendered application resources against the compact-lab quota."""

import argparse
from decimal import Decimal
from pathlib import Path

import yaml

QUOTA = {
    "pods": Decimal(8),
    "services": Decimal(4),
    "cpu": Decimal(4),
    "memory": Decimal(12),
}
RESERVE = {
    "pods": Decimal(1),
    "services": Decimal(0),
    "cpu": Decimal("0.5"),
    "memory": Decimal(1),
}
APPLICATION_COMPONENTS = {
    "gateway",
    "embedding",
    "retrieval",
    "ingestion",
}


def cpu_cores(value: str) -> Decimal:
    return Decimal(value[:-1]) / 1000 if value.endswith("m") else Decimal(value)


def memory_gib(value: str) -> Decimal:
    units = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30}
    for suffix, multiplier in units.items():
        if value.endswith(suffix):
            return Decimal(value[: -len(suffix)]) * multiplier / Decimal(2**30)
    return Decimal(value) / Decimal(2**30)


def storage_bytes(value: str) -> Decimal:
    return memory_gib(value) * Decimal(2**30)


def validate(resources: list[dict]) -> dict[str, Decimal]:
    deployments = [item for item in resources if item["kind"] == "Deployment"]
    stateful_sets = [
        item for item in resources if item["kind"] == "StatefulSet"
    ]
    workloads = deployments + stateful_sets
    services = [item for item in resources if item["kind"] == "Service"]
    config_maps = [item for item in resources if item["kind"] == "ConfigMap"]
    actual = {
        "pods": Decimal(0),
        "services": Decimal(len(services)),
        "cpu": Decimal(0),
        "memory": Decimal(0),
    }
    components = {
        item["spec"]["template"]["metadata"]["labels"].get(
            "app.kubernetes.io/component"
        ): item
        for item in deployments
    }
    if set(components) != APPLICATION_COMPONENTS:
        missing = APPLICATION_COMPONENTS - set(components)
        extra = set(components) - APPLICATION_COMPONENTS
        raise ValueError(
            "invalid application topology: "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    stateful_components = {
        item["spec"]["template"]["metadata"]["labels"].get(
            "app.kubernetes.io/component"
        ): item
        for item in stateful_sets
    }
    if set(stateful_components) != {"postgres"}:
        raise ValueError("compact-lab requires one PostgreSQL StatefulSet")
    component_configs = {
        component: item
        for item in config_maps
        for component in APPLICATION_COMPONENTS
        if item.get("metadata", {}).get("name", "").endswith(
            f"-{component}"
        )
    }
    if set(component_configs) != APPLICATION_COMPONENTS:
        missing = APPLICATION_COMPONENTS - set(component_configs)
        raise ValueError(
            "missing application ConfigMaps: " + ", ".join(sorted(missing))
        )
    generation_url = str(
        component_configs["gateway"].get("data", {}).get(
            "RAG_GENERATION_BASE_URL", ""
        )
    ).strip()
    if not generation_url:
        raise ValueError(
            "Gateway requires RAG_GENERATION_BASE_URL"
        )
    ingestion_data = component_configs["ingestion"].get("data", {})
    stale_after = float(
        ingestion_data["RAG_INGESTION_STALE_AFTER_SECONDS"]
    )
    heartbeat = float(
        ingestion_data["RAG_INGESTION_JOB_HEARTBEAT_SECONDS"]
    )
    if heartbeat >= stale_after:
        raise ValueError(
            "Ingestion job heartbeat must be less than stale threshold"
        )
    gateway = components["gateway"]
    if gateway["spec"].get("replicas", 1) != 1:
        raise ValueError("MVP Gateway must declare exactly one replica")
    if components["retrieval"]["spec"].get("replicas", 1) != 1:
        raise ValueError("Milvus Lite Retrieval must have exactly one replica")
    gateway_volumes = gateway["spec"]["template"]["spec"].get("volumes", [])
    if any("persistentVolumeClaim" in item for item in gateway_volumes):
        raise ValueError("Gateway must not mount persistent volumes")
    gateway_tmp = next(
        (item for item in gateway_volumes if item.get("name") == "tmp"),
        None,
    )
    if not (
        gateway_tmp
        and gateway_tmp.get("emptyDir", {}).get("sizeLimit")
    ):
        raise ValueError("Gateway tmp emptyDir must declare a sizeLimit")
    max_upload_bytes = Decimal(
        component_configs["gateway"].get("data", {})[
            "RAG_MAX_UPLOAD_BYTES"
        ]
    )
    tmp_limit = storage_bytes(gateway_tmp["emptyDir"]["sizeLimit"])
    if max_upload_bytes >= tmp_limit:
        raise ValueError(
            "Gateway max upload must be less than tmp emptyDir sizeLimit"
        )
    missing_probes = []
    all_components = {**components, **stateful_components}
    for component, workload in all_components.items():
        containers = workload["spec"]["template"]["spec"]["containers"]
        for container in containers:
            required = {"startupProbe", "livenessProbe"}
            if component != "ingestion":
                required.add("readinessProbe")
            absent = sorted(required - set(container))
            if absent:
                missing_probes.append(
                    f"{workload['metadata']['name']}/{container['name']}:"
                    + ",".join(absent)
                )
    if missing_probes:
        raise ValueError("missing health probes: " + "; ".join(missing_probes))
    for component, deployment in components.items():
        volumes = deployment["spec"]["template"]["spec"].get("volumes", [])
        pvc_volumes = [item for item in volumes if "persistentVolumeClaim" in item]
        if component == "embedding":
            if len(pvc_volumes) != 1:
                raise ValueError("Embedding must mount exactly one model PVC")
        elif component == "retrieval":
            if len(pvc_volumes) != 1:
                raise ValueError(
                    "Milvus Lite Retrieval must own exactly one PVC"
                )
        elif pvc_volumes:
            raise ValueError(f"{component} must not mount application data PVCs")
    missing_requests = []
    for workload in workloads:
        replicas = Decimal(workload["spec"].get("replicas", 1))
        actual["pods"] += replicas
        for container in workload["spec"]["template"]["spec"]["containers"]:
            requests = container.get("resources", {}).get("requests", {})
            if not requests.get("cpu") or not requests.get("memory"):
                missing_requests.append(
                    f"{workload['metadata']['name']}/{container['name']}"
                )
                continue
            component = workload["spec"]["template"]["metadata"][
                "labels"
            ].get("app.kubernetes.io/component")
            if component == "gateway" and not requests.get(
                "ephemeral-storage"
            ):
                missing_requests.append(
                    f"{workload['metadata']['name']}/{container['name']}"
                    ":ephemeral-storage"
                )
            actual["cpu"] += cpu_cores(str(requests["cpu"])) * replicas
            actual["memory"] += memory_gib(str(requests["memory"])) * replicas
    if missing_requests:
        raise ValueError(
            "missing CPU or memory requests: " + ", ".join(missing_requests)
        )
    failures = [
        name
        for name in QUOTA
        if actual[name] + RESERVE[name] > QUOTA[name]
    ]
    if failures:
        raise ValueError(
            "compact-lab quota or reserve exceeded: " + ", ".join(failures)
        )
    return actual


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    resources = [item for item in yaml.safe_load_all(args.manifest.read_text()) if item]
    try:
        actual = validate(resources)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"pods={actual['pods']}/8 services={actual['services']}/4 "
        f"cpu={actual['cpu']}/4 memory_gib={actual['memory']}/12 "
        "reserve=1pod,0.5cpu,1Gi"
    )


if __name__ == "__main__":
    main()
