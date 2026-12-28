use std::time::Instant;

use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::js::Types;

#[gc_struct]
struct PerformanceCapture {
    #[ignore_trace]
    time_origin: Instant,
}

fn performance_now(
    _args: &[<Types as JsTypes>::JsValue],
    _this: <Types as JsTypes>::JsValue,
    captures: &PerformanceCapture,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<<Types as JsTypes>::JsValue, Types> {
    let elapsed_millis = captures.time_origin.elapsed().as_secs_f64() * 1000.0;
    Ok(ec.value_from_number(elapsed_millis))
}

/// <https://w3c.github.io/hr-time/#the-performance-interface>
pub(crate) fn install_performance_namespace(
    ec: &mut dyn ExecutionContext<Types>,
    time_origin: Instant,
) -> Completion<(), Types> {
    let performance_object = ec.create_plain_object(None);
    let now_key = ec.property_key_from_str("now");
    let now_name = now_key.clone();
    let now_function = crate::js::create_builtin_fn_with_traced_captures(
        ec,
        PerformanceCapture { time_origin },
        performance_now,
        0,
        now_name,
        false,
    );
    ec.set(
        performance_object.clone(),
        now_key,
        <Types as JsTypes>::value_from_object(<Types as JsTypes>::object_from_function(
            now_function,
        )),
        false,
    )?;
    let global = ec.realm_global_object();
    ec.set(
        global,
        ec.property_key_from_str("performance"),
        <Types as JsTypes>::value_from_object(performance_object),
        false,
    )
}
