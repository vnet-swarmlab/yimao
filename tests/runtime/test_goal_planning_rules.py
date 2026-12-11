from sn_agent.runtime.goal import initial_planning, model_goal_reviewer
from sn_agent.runtime.goal.planning import GOAL_GRANULARITY_RULES


def test_independent_results_must_be_split_into_separate_goals():
    assert "只包含一个可独立验收的结果" in GOAL_GRANULARITY_RULES
    assert "互不依赖" in GOAL_GRANULARITY_RULES and "另一个 pending" in GOAL_GRANULARITY_RULES
    # Repetition inside one result stays one goal, and the existing floor is kept.
    assert "累计达标" in GOAL_GRANULARITY_RULES and "10步以内" in GOAL_GRANULARITY_RULES


def test_every_goal_planning_prompt_uses_the_shared_granularity_rules():
    assert initial_planning.GOAL_GRANULARITY_RULES is GOAL_GRANULARITY_RULES
    assert model_goal_reviewer.GOAL_GRANULARITY_RULES is GOAL_GRANULARITY_RULES


def test_exploration_action_rules_are_shared_by_initial_planning_and_review():
    from sn_agent.runtime.goal.planning import EXPLORATION_ACTION_RULES

    assert "探索服务于行动" in EXPLORATION_ACTION_RULES
    assert "收益递减" in EXPLORATION_ACTION_RULES and "必须是行动" in EXPLORATION_ACTION_RULES
    assert initial_planning.EXPLORATION_ACTION_RULES is EXPLORATION_ACTION_RULES
    assert model_goal_reviewer.EXPLORATION_ACTION_RULES is EXPLORATION_ACTION_RULES
