//! Drive one Goal send from its persisted handoff through Action dispatches.
//! The Python adapters supply observed state after each authorized operation.
use serde::Deserialize;
use serde_json::{json, Value};
use std::io;

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    Open {
        state: String,
        review: Option<String>,
        budget: Option<i64>,
    },
    Ready {
        state: String,
        review: Option<String>,
    },
    Report {
        state: String,
        review: Option<String>,
        steps: i64,
        reason: String,
    },
}

#[derive(PartialEq)]
enum Phase {
    Open,
    Ready,
    Report,
    Done,
}

pub(crate) struct Scheduler {
    phase: Phase,
    remaining: Option<i64>,
    recovery_used: bool,
}

impl Scheduler {
    pub(crate) fn new() -> Self {
        Self {
            phase: Phase::Open,
            remaining: None,
            recovery_used: false,
        }
    }

    pub(crate) fn respond(&mut self, request: &str) -> io::Result<String> {
        let event = serde_json::from_str(request)?;
        let command = self.handle(event)?;
        Ok(serde_json::to_string(&command)?)
    }

    fn stop(&mut self, reason: &str) -> Value {
        self.phase = Phase::Done;
        json!({"command": "finish", "reason": reason})
    }

    fn ready(&mut self, state: &str, review: Option<&str>) -> Value {
        if matches!(state, "current_goal" | "executing") && self.remaining.is_none_or(|n| n > 0) {
            self.phase = Phase::Report;
            return json!({"command": "run_action", "budget": self.remaining});
        }
        self.finish_review(state, review)
    }

    fn finish_review(&mut self, state: &str, review: Option<&str>) -> Value {
        let reason = match (state, review) {
            ("waiting_for_user", _) => "goal_waiting_for_user",
            (_, Some("reflection_retryable")) => "goal_reflection_retryable",
            (_, Some("completed_root")) => "goal_completed",
            (_, Some("blocked")) => "goal_blocked",
            ("terminated", _) => "goal_terminated",
            _ => "max_iterations",
        };
        self.stop(reason)
    }

    fn handle(&mut self, event: Event) -> io::Result<Value> {
        let command = match event {
            Event::Open {
                state,
                review,
                budget,
            } if self.phase == Phase::Open => {
                self.remaining = budget;
                let command = match state.as_str() {
                    "idle" => "start",
                    "waiting_for_user" => "reply",
                    "waiting_for_goal" if review.as_deref() == Some("completed_root") => {
                        return Ok(self.stop("goal_completed"));
                    }
                    "waiting_for_goal" => "retry_review",
                    _ => return Ok(self.ready(&state, review.as_deref())),
                };
                self.phase = Phase::Ready;
                json!({"command": command})
            }
            Event::Ready { state, review } if self.phase == Phase::Ready => {
                self.ready(&state, review.as_deref())
            }
            Event::Report {
                state,
                review,
                steps,
                reason,
            } if self.phase == Phase::Report => {
                if let Some(remaining) = &mut self.remaining {
                    *remaining = remaining.saturating_sub(steps.max(1));
                }
                let review = review.as_deref();
                match reason.as_str() {
                    "output_recovery_failed"
                        if matches!(
                            review,
                            Some("ask" | "completed_root" | "blocked" | "reflection_retryable")
                        ) =>
                    {
                        self.finish_review(&state, review)
                    }
                    "output_recovery_failed"
                        if review == Some("dispatch")
                            && matches!(state.as_str(), "current_goal" | "executing")
                            && !self.recovery_used =>
                    {
                        self.recovery_used = true;
                        self.ready(&state, review)
                    }
                    "completed"
                    | "final_answer"
                    | "goal_handoff"
                    | "goal_consultation"
                    | "objective_completed" => self.ready(&state, review),
                    _ => {
                        self.phase = Phase::Done;
                        json!({"command": "finish_action"})
                    }
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected Goal scheduler event",
                ))
            }
        };
        Ok(command)
    }
}
