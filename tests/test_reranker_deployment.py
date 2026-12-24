"""Helm rendering tests for the CPU reranker deployment."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.fixture(scope="module")
def rendered_resources():
    if shutil.which("helm") is None:
        pytest.skip("helm is not installed")
    root = Path(__file__).resolve().parent.parent
    output = subprocess.run(
        [
            "helm",
            "template",
            "ragbench-standalone",
            str(root / "deploy/helm/ragbench"),
            "--namespace",
            "ragbench-standalone",
            "-f",
            str(root / "deploy/environments/lab-standalone/values.yaml"),
            "--set",
            "reranker.enabled=true",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [resource for resource in yaml.safe_load_all(output) if resource]


def find_resource(resources, kind, name):
    return next(
        resource
        for resource in resources
        if resource["kind"] == kind
        and resource["metadata"]["name"] == name
    )


def test_reranker_deployment_uses_cpu_and_model_claim(rendered_resources):
    deployment = find_resource(
        rendered_resources,
        "Deployment",
        "ragbench-standalone-ragbench-reranker",
    )
    pod_spec = deployment["spec"]["template"]["spec"]
    container = pod_spec["containers"][0]

    annotations = deployment["spec"]["template"]["metadata"]["annotations"]
    assert annotations["sidecar.istio.io/inject"] == "true"
    assert annotations["sidecar.istio.io/proxyCPU"] == "10m"
    assert annotations["sidecar.istio.io/proxyCPULimit"] == "200m"
    assert container["resources"]["requests"]["cpu"] == "100m"
    assert "nvidia.com/gpu" not in container["resources"]["requests"]
    assert "nvidia.com/gpu" not in container["resources"]["limits"]
    assert "ragbench-reranker-gpu" not in container["image"]
    assert pod_spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == (
        "ragbench-standalone-reranker-model"
    )
    assert container["startupProbe"] and container["readinessProbe"]


def test_embedding_deployment_uses_its_verified_cpu_image(rendered_resources):
    """The embedding component pins its own image: the model needs the
    Transformers 5 runtime that only cpu-20260827 carries, so it must not fall
    back to the newer common image."""
    deployment = find_resource(
        rendered_resources,
        "Deployment",
        "ragbench-standalone-ragbench-embedding",
    )
    container = deployment["spec"]["template"]["spec"]["containers"][0]

    values = yaml.safe_load(
        (
            Path(__file__).resolve().parent.parent
            / "deploy/environments/lab-standalone/values.yaml"
        ).read_text(encoding="utf-8")
    )
    configured_image = values["embedding"]["image"]
    assert container["image"] == (
        f"{configured_image['repository']}@{configured_image['digest']}"
    )
    assert container["image"] != (
        f"{values['image']['repository']}@{values['image']['digest']}"
    )
    assert "nvidia.com/gpu" not in container["resources"]["requests"]


def test_reranker_uses_cpu_device(rendered_resources):
    config = find_resource(
        rendered_resources,
        "ConfigMap",
        "ragbench-standalone-ragbench-reranker",
    )["data"]

    assert config["RAG_DEVICE"] == "cpu"


def test_gateway_enables_reranker_target(rendered_resources):
    config = find_resource(
        rendered_resources,
        "ConfigMap",
        "ragbench-standalone-ragbench-gateway",
    )["data"]

    assert config["RAG_RERANKER_ENABLED"] == "true"
    assert config["RAG_RERANKER_GRPC_TARGET"].endswith("-reranker:50054")
