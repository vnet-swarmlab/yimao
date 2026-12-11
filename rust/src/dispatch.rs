//! Decisions for one agent run: iteration admission, review checkpoints and tool batches.

use std::io;

pub(crate) struct Dispatch {
    iteration: i128,
    iteration_limit: Option<i128>,
    token_limit: Option<i128>,
    checkpoints: Vec<Option<i128>>,
}

impl Dispatch {
    pub(crate) fn new(args: &[String]) -> io::Result<Self> {
        let [iteration_limit, token_limit, checkpoints] = args else {
            return Err(invalid(
                "dispatch requires two limits and checkpoint thresholds",
            ));
        };
        Ok(Self {
            iteration: 0,
            iteration_limit: limit(iteration_limit)?,
            token_limit: limit(token_limit)?,
            checkpoints: checkpoints
                .split(',')
                .filter(|threshold| !threshold.is_empty())
                .map(|threshold| number(threshold).map(Some))
                .collect::<io::Result<_>>()?,
        })
    }

    fn advance(&mut self, tokens: i128) -> String {
        if self
            .iteration_limit
            .is_some_and(|limit| self.iteration >= limit)
        {
            return "iterations".to_owned();
        }
        if self.token_limit.is_some_and(|limit| tokens >= limit) {
            return format!("tokens {}", self.iteration);
        }
        let iteration = self.iteration;
        self.iteration += 1;
        format!("turn {iteration}")
    }

    fn checkpoint(&mut self) -> String {
        for (index, threshold) in self.checkpoints.iter_mut().enumerate() {
            if threshold.is_some_and(|value| self.iteration >= value) {
                *threshold = None;
                return index.to_string();
            }
        }
        "-".to_owned()
    }

    pub(crate) fn respond(&mut self, request: &str) -> io::Result<String> {
        if request == "checkpoint" {
            return Ok(self.checkpoint());
        }
        let (verb, argument) = request
            .split_once(' ')
            .ok_or_else(|| invalid("missing dispatch argument"))?;
        match verb {
            "next" => Ok(self.advance(number(argument)?)),
            "batches" => batches(argument),
            _ => Err(invalid("unknown dispatch request")),
        }
    }
}

fn batches(profile: &str) -> io::Result<String> {
    let mut lengths = Vec::new();
    let mut concurrent = 0;
    for kind in profile.bytes().chain([b'0']) {
        match kind {
            b'1' => {
                concurrent += 1;
            }
            b'0' => {
                if concurrent > 0 {
                    lengths.push(concurrent);
                    concurrent = 0;
                }
                lengths.push(1);
            }
            _ => return Err(invalid("invalid tool batch profile")),
        }
    }
    lengths.pop(); // The final serial marker only flushes the last parallel group.
    Ok(lengths
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(","))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn number(text: &str) -> io::Result<i128> {
    text.parse().map_err(|_| invalid("invalid dispatch number"))
}

fn limit(text: &str) -> io::Result<Option<i128>> {
    if text == "-" {
        Ok(None)
    } else {
        number(text).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_iteration_exhaustion_before_token_exhaustion() {
        let mut dispatch = Dispatch {
            iteration: 0,
            iteration_limit: Some(1),
            token_limit: Some(8),
            checkpoints: vec![],
        };
        assert_eq!(dispatch.advance(7), "turn 0");
        assert_eq!(dispatch.advance(8), "iterations");

        dispatch.iteration_limit = None;
        assert_eq!(dispatch.advance(8), "tokens 1");
        assert_eq!(dispatch.advance(7), "turn 1");
    }

    #[test]
    fn emits_first_due_checkpoint_once() {
        let mut dispatch = Dispatch {
            iteration: 1,
            iteration_limit: None,
            token_limit: None,
            checkpoints: vec![Some(2), Some(1)],
        };
        assert_eq!(dispatch.checkpoint(), "1");
        assert_eq!(dispatch.checkpoint(), "-");
        assert_eq!(dispatch.advance(0), "turn 1");
        assert_eq!(dispatch.checkpoint(), "0");
        assert_eq!(dispatch.checkpoint(), "-");
    }

    #[test]
    fn serial_calls_are_barriers_between_concurrent_groups() {
        assert_eq!(batches("11000111").unwrap(), "2,1,1,1,3");
        assert_eq!(batches("000").unwrap(), "1,1,1");
        assert_eq!(batches("").unwrap(), "");
    }
}
