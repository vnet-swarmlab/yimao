from sn_agent.runtime.task_contract import ResourceClaim, TaskContract


def test_generic_contract_detects_only_overlapping_claim_conflicts():
    previous = TaskContract.build([
        ResourceClaim("database", "host", "db-a.example"),
        ResourceClaim("database", "identity", "reader"),
    ])
    current = TaskContract.build([
        ResourceClaim("database", "host", "db-a.example"),
        ResourceClaim("database", "identity", "writer"),
    ])
    assert current.conflicts(previous) == ({
        "namespace": "database",
        "key": "identity",
        "previous": "reader",
        "current": "writer",
    },)


def test_contract_round_trip_and_namespace_selection():
    contract = TaskContract.build([
        ResourceClaim("browser", "profile", "work"),
        ResourceClaim("repo", "path", "/tmp/project"),
    ])
    restored = TaskContract.from_dict(contract.to_dict())
    assert restored == contract
    assert restored.select("browser") == {"profile": "work"}


def test_partial_latest_contract_overlays_previous_unspecified_claims():
    previous = TaskContract.build([
        ResourceClaim("service", "host", "api.example"),
        ResourceClaim("service", "identity", "alice"),
    ])
    explicit = TaskContract.build([
        ResourceClaim("service", "host", "api-v2.example"),
    ])
    effective = TaskContract.merge((previous, explicit))
    assert effective.select("service") == {
        "host": "api-v2.example",
        "identity": "alice",
    }
