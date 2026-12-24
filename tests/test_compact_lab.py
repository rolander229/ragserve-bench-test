"""Tests for the compact-lab multi-service resource gate."""

import pytest

from scripts.validate_compact_lab import validate


def deployment(component, *, replicas=1, cpu="100m", memory="128Mi"):
    requests = {"cpu": cpu, "memory": memory}
    volumes = []
    if component == "gateway":
        requests["ephemeral-storage"] = "128Mi"
        volumes = [{"name": "tmp", "emptyDir": {"sizeLimit": "128Mi"}}]
    elif component == "embedding":
        volumes = [
            {"name": "model", "persistentVolumeClaim": {"claimName": "model"}}
        ]
    elif component == "retrieval":
        volumes = [
            {"name": "milvus", "persistentVolumeClaim": {"claimName": "milvus"}}
        ]
    container = {
        "name": component,
        "resources": {"requests": requests},
        "startupProbe": {},
        "livenessProbe": {},
    }
    if component != "ingestion":
        container["readinessProbe"] = {}
    return {
        "kind": "Deployment",
        "metadata": {"name": component},
        "spec": {
            "replicas": replicas,
            "template": {
                "metadata": {
                    "labels": {"app.kubernetes.io/component": component}
                },
                "spec": {"volumes": volumes, "containers": [container]},
            },
        },
    }


def postgres():
    return {
        "kind": "StatefulSet",
        "metadata": {"name": "postgres"},
        "spec": {
            "replicas": 1,
            "template": {
                "metadata": {
                    "labels": {"app.kubernetes.io/component": "postgres"}
                },
                "spec": {
                    "containers": [
                        {
                            "name": "postgres",
                            "resources": {
                                "requests": {"cpu": "250m", "memory": "512Mi"}
                            },
                            "startupProbe": {},
                            "readinessProbe": {},
                            "livenessProbe": {},
                        }
                    ]
                },
            },
        },
    }


def config(component):
    data = {}
    if component == "gateway":
        data = {
            "RAG_MAX_UPLOAD_BYTES": str(10 * 1024 * 1024),
            "RAG_GENERATION_BASE_URL": "http://llm.example/v1",
        }
    elif component == "ingestion":
        data = {
            "RAG_INGESTION_STALE_AFTER_SECONDS": "600",
            "RAG_INGESTION_JOB_HEARTBEAT_SECONDS": "30",
        }
    return {
        "kind": "ConfigMap",
        "metadata": {"name": f"ragbench-{component}"},
        "data": data,
    }


def topology():
    components = ("gateway", "embedding", "retrieval", "ingestion")
    resources = [deployment(component) for component in components]
    resources.append(postgres())
    resources.extend(config(component) for component in components)
    resources.extend(
        {"kind": "Service", "metadata": {"name": name}}
        for name in ("gateway", "embedding", "retrieval", "postgres")
    )
    return resources


def find(resources, kind, name):
    return next(
        item
        for item in resources
        if item["kind"] == kind and item["metadata"]["name"] == name
    )


def test_validate_accepts_milvus_lite_mvp():
    actual = validate(topology())

    assert actual["pods"] == 5
    assert actual["services"] == 4


def test_validate_rejects_missing_resource_requests():
    resources = topology()
    del find(resources, "Deployment", "embedding")["spec"]["template"]["spec"][
        "containers"
    ][0]["resources"]["requests"]["cpu"]

    with pytest.raises(ValueError, match="missing CPU or memory requests"):
        validate(resources)


def test_validate_rejects_profile_without_pod_reserve():
    resources = topology()
    find(resources, "Deployment", "ingestion")["spec"]["replicas"] = 4

    with pytest.raises(ValueError, match="quota or reserve exceeded: pods"):
        validate(resources)


def test_validate_rejects_gateway_persistent_volume():
    resources = topology()
    find(resources, "Deployment", "gateway")["spec"]["template"]["spec"][
        "volumes"
    ] = [{"name": "data", "persistentVolumeClaim": {"claimName": "data"}}]

    with pytest.raises(ValueError, match="Gateway must not mount persistent"):
        validate(resources)


def test_validate_rejects_retrieval_without_its_pvc():
    resources = topology()
    find(resources, "Deployment", "retrieval")["spec"]["template"]["spec"][
        "volumes"
    ] = []

    with pytest.raises(ValueError, match="Retrieval must own exactly one PVC"):
        validate(resources)


def test_validate_rejects_multiple_retrieval_replicas():
    resources = topology()
    find(resources, "Deployment", "retrieval")["spec"]["replicas"] = 2

    with pytest.raises(ValueError, match="exactly one replica"):
        validate(resources)


def test_validate_rejects_unbounded_gateway_tmp():
    resources = topology()
    find(resources, "Deployment", "gateway")["spec"]["template"]["spec"][
        "volumes"
    ] = [{"name": "tmp", "emptyDir": {}}]

    with pytest.raises(ValueError, match="sizeLimit"):
        validate(resources)


def test_validate_rejects_missing_generation_backend():
    resources = topology()
    find(resources, "ConfigMap", "ragbench-gateway")["data"][
        "RAG_GENERATION_BASE_URL"
    ] = ""

    with pytest.raises(ValueError, match="RAG_GENERATION_BASE_URL"):
        validate(resources)


def test_validate_rejects_job_heartbeat_at_stale_threshold():
    resources = topology()
    data = find(resources, "ConfigMap", "ragbench-ingestion")["data"]
    data["RAG_INGESTION_STALE_AFTER_SECONDS"] = "30"
    data["RAG_INGESTION_JOB_HEARTBEAT_SECONDS"] = "30"

    with pytest.raises(ValueError, match="heartbeat"):
        validate(resources)


def test_validate_rejects_missing_health_probe():
    resources = topology()
    del find(resources, "StatefulSet", "postgres")["spec"]["template"]["spec"][
        "containers"
    ][0]["livenessProbe"]

    with pytest.raises(ValueError, match="missing health probes"):
        validate(resources)
