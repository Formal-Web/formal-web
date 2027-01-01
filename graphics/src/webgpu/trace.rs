//! Trace events for `verification/tla_specs/WebGPU.tla`.
//!
//! Device-timeline handlers trace the steps they run, and each wgpu call that
//! enqueues queue work is followed by the Queue-timeline steps of that work.

use ipc_messages::webgpu::{ClientId, ObjectId, RequestId};
use verification::{TraceSender, log_event as send_log_event};

pub(super) fn trace_id(client: ClientId, id: ObjectId) -> String {
    format!("{}:{}", client.uuid, id.0)
}

pub(super) fn request_id(client: ClientId, request: RequestId) -> String {
    format!("{}:{}", client.uuid, request.0)
}

pub(super) fn client_id(client: ClientId) -> String {
    client.uuid.to_string()
}

pub(super) fn log_event(sender: &TraceSender, event: &str, args: Vec<String>) {
    send_log_event(sender, "WebGPU", "formal-web:graphics", event, args);
}
