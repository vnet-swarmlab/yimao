"""Public entry point for the authoritative Goal/Action dashboard."""
from sn_agent.runtime.goal.dashboard import GoalDashboard, build_dashboard_data, main

__all__ = ["GoalDashboard", "build_dashboard_data", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
