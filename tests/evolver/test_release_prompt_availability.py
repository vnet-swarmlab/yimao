from sn_agent.evolver.deployer import release_prompt_assets_available
from sn_agent.runtime.fragment_store import Chunk, FragmentStore


def test_builtin_skills_do_not_prove_release_availability(tmp_path):
    assert not release_prompt_assets_available(tmp_path / "data", tmp_path / "workspace")


def test_released_skill_is_discoverable_not_automatically_invoked(tmp_path):
    data = tmp_path / "data"
    path = data / "evolver" / "release_bundles" / "v1" / "skills" / "alpha" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: alpha\n---\nprocedure")
    pointer = data / "evolver" / "channels" / "stable.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text('{"version":"v1"}')
    assert release_prompt_assets_available(data, tmp_path / "workspace")
    assert not release_prompt_assets_available(data, tmp_path / "workspace", disabled_skills=["alpha"])
    # Workspace overrides hide the release, and must not create a false positive.
    override = tmp_path / "workspace" / "skills" / "alpha" / "SKILL.md"
    override.parent.mkdir(parents=True)
    override.write_text("local override")
    assert not release_prompt_assets_available(data, tmp_path / "workspace")


def test_release_rules_are_checked_through_real_recipe_renderer(tmp_path):
    data = tmp_path / "data"
    store = FragmentStore()
    recipe = store.add_chunk(("inspect", "decision"), Chunk("rule", "text", "actual rule"))
    path = data / "evolver" / "recipes.json"
    store.save(path)
    assert not release_prompt_assets_available(data, tmp_path / "workspace")
    recipe.state = "validated"
    store.save(path)
    assert release_prompt_assets_available(data, tmp_path / "workspace")
    recipe.state = "removed"
    store.save(path)
    assert not release_prompt_assets_available(data, tmp_path / "workspace")
