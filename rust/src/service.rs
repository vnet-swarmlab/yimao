//! Multiplex Goal and Action schedulers over one session-owned pipe.

use crate::{dispatch::Dispatch, goal::Scheduler};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{hash_map::Entry, HashMap};
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Goal,
    Dispatch,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Open {
        id: u64,
        kind: Kind,
        args: Vec<String>,
    },
    Exchange {
        id: u64,
        line: String,
    },
    Close {
        id: u64,
    },
}

enum Controller {
    Goal(Scheduler),
    Dispatch(Dispatch),
}

impl Controller {
    fn open(kind: Kind, args: &[String]) -> io::Result<Self> {
        match kind {
            Kind::Goal if args.is_empty() => Ok(Self::Goal(Scheduler::new())),
            Kind::Goal => Err(invalid("Goal scheduler takes no arguments")),
            Kind::Dispatch => Ok(Self::Dispatch(Dispatch::new(args)?)),
        }
    }

    fn exchange(&mut self, line: &str) -> io::Result<String> {
        match self {
            Self::Goal(scheduler) => scheduler.respond(line),
            Self::Dispatch(dispatch) => dispatch.respond(line),
        }
    }
}

#[derive(Default)]
struct Service {
    controllers: HashMap<u64, Controller>,
}

impl Service {
    fn respond(&mut self, line: &str) -> Value {
        let reply = serde_json::from_str(line)
            .map_err(io::Error::from)
            .and_then(|request| self.handle(request));
        match reply {
            Ok(reply) => json!({"ok": true, "reply": reply}),
            Err(error) => json!({"ok": false, "error": error.to_string()}),
        }
    }

    fn handle(&mut self, request: Request) -> io::Result<String> {
        match request {
            Request::Open { id, kind, args } => match self.controllers.entry(id) {
                Entry::Vacant(entry) => {
                    entry.insert(Controller::open(kind, &args)?);
                    Ok(String::new())
                }
                Entry::Occupied(_) => Err(invalid(format!("controller {id} is already open"))),
            },
            Request::Exchange { id, line } => self
                .controllers
                .get_mut(&id)
                .ok_or_else(|| invalid(format!("controller {id} is not open")))?
                .exchange(&line),
            Request::Close { id } => {
                self.controllers
                    .remove(&id)
                    .ok_or_else(|| invalid(format!("controller {id} is not open")))?;
                Ok(String::new())
            }
        }
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

pub fn run() -> io::Result<()> {
    let mut service = Service::default();
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        serde_json::to_writer(&mut output, &service.respond(&line?))?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(service: &mut Service, request: Value) -> Value {
        service.respond(&request.to_string())
    }

    #[test]
    fn interleaves_goal_and_action_without_sharing_budgets() {
        let mut service = Service::default();
        let ok = json!({"ok": true, "reply": ""});
        assert_eq!(
            request(
                &mut service,
                json!({"op":"open","id":1,"kind":"goal","args":[]})
            ),
            ok
        );
        for id in [2, 3] {
            assert_eq!(
                request(
                    &mut service,
                    json!({"op":"open","id":id,"kind":"dispatch","args":["2","-",""]})
                ),
                ok
            );
        }

        let goal_open = json!({"event":"open","state":"current_goal","review":null,"budget":5});
        let goal_reply = request(
            &mut service,
            json!({"op":"exchange","id":1,"line":goal_open.to_string()}),
        );
        let command: Value = serde_json::from_str(goal_reply["reply"].as_str().unwrap()).unwrap();
        assert_eq!(command, json!({"command":"run_action","budget":5}));

        for id in [2, 3] {
            assert_eq!(
                request(
                    &mut service,
                    json!({"op":"exchange","id":id,"line":"next 0"})
                )["reply"],
                "turn 0"
            );
        }
        assert_eq!(request(&mut service, json!({"op":"close","id":2})), ok);
        assert_eq!(
            request(
                &mut service,
                json!({"op":"exchange","id":3,"line":"next 0"})
            )["reply"],
            "turn 1"
        );

        let goal_report = json!({"event":"report","state":"current_goal","review":null,"steps":2,"reason":"completed"});
        let goal_reply = request(
            &mut service,
            json!({"op":"exchange","id":1,"line":goal_report.to_string()}),
        );
        let command: Value = serde_json::from_str(goal_reply["reply"].as_str().unwrap()).unwrap();
        assert_eq!(command, json!({"command":"run_action","budget":3}));
    }

    #[test]
    fn invalid_requests_do_not_replace_or_stop_a_controller() {
        let mut service = Service::default();
        let open = json!({"op":"open","id":1,"kind":"dispatch","args":["2","-",""]});
        assert_eq!(request(&mut service, open.clone())["ok"], true);
        assert_eq!(
            request(
                &mut service,
                json!({"op":"exchange","id":1,"line":"next 0"})
            )["reply"],
            "turn 0"
        );
        assert_eq!(request(&mut service, open)["ok"], false);
        assert_eq!(service.respond("{not json")["ok"], false);
        assert_eq!(
            request(
                &mut service,
                json!({"op":"exchange","id":1,"line":"next invalid"})
            )["ok"],
            false
        );
        assert_eq!(
            request(
                &mut service,
                json!({"op":"exchange","id":2,"line":"next 0"})
            )["ok"],
            false
        );
        assert_eq!(
            request(
                &mut service,
                json!({"op":"exchange","id":1,"line":"next 0"})
            )["reply"],
            "turn 1"
        );
    }
}
