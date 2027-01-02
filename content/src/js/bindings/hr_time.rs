use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::hr_time::Performance;
use crate::js::Types;
use crate::webidl::bindings::{
    InterfaceDefinition, OperationDef, WebIdlInterface, create_interface_instance,
};

type JsValue = <Types as JsTypes>::JsValue;

impl WebIdlInterface<Types> for Performance {
    const NAME: &'static str = "Performance";

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        def.add_operation(OperationDef {
            id: "now",
            length: 0,
            method: performance_now,
            static_: false,
            unforgeable: false,
            promise_type: false,
            exposed: None,
        });
    }
}

fn performance_now(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let object = Types::value_as_object(this)
        .ok_or_else(|| ec.new_type_error("Performance receiver is not an object"))?;
    let performance = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<Performance>().cloned())
        .ok_or_else(|| ec.new_type_error("receiver is not a Performance"))?;
    Ok(ec.value_from_number(performance.now()))
}

pub(crate) fn install_performance_object(
    ec: &mut dyn ExecutionContext<Types>,
    time_origin: std::time::Instant,
) -> Completion<(), Types> {
    let object =
        create_interface_instance::<Types, Performance>(Performance::new(time_origin), ec)?;
    let global = ec.realm_global_object();
    ec.set(
        global,
        ec.property_key_from_str("performance"),
        Types::value_from_object(object),
        false,
    )
}
