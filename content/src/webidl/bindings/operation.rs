use js_engine::gc_struct;
use js_engine::{
    Completion, ExecutionContext, JsEngine, JsTypes, JsTypesWithRealm, PropertyDescriptor,
};

/// Describes a single operation (method) on an interface.
///
/// https://webidl.spec.whatwg.org/#dfn-operation
///
/// Generic fn pointer: receives `&Ty::JsValue`, `&[Ty::JsValue]`, and
/// `&mut dyn ExecutionContext<Ty>`.  Binding functions use
/// `Ty::value_as_object` and `ec.with_platform_data` for upcast/downcast,
/// avoiding engine-specific dependencies.
type NativeMethod<T> = fn(
    &<T as JsTypes>::JsValue,
    &[<T as JsTypes>::JsValue],
    &mut dyn ExecutionContext<T>,
) -> Completion<<T as JsTypes>::JsValue, T>;

pub(crate) struct OperationDef<T: JsTypes> {
    pub id: &'static str,
    pub length: usize,
    pub method: NativeMethod<T>,
    pub static_: bool,
    pub unforgeable: bool,
    pub promise_type: bool,
    /// Optional exposure restriction, e.g. "Window" or "Window,Worker".
    /// `None` means exposed in all realms (the common case).
    /// Implements Step 1.1 of <https://webidl.spec.whatwg.org/#define-the-operations>.
    pub exposed: Option<&'static str>,
}

/// <https://webidl.spec.whatwg.org/#define-the-regular-operations>
pub(crate) fn define_regular_operations<Ty, E>(
    engine: &mut E,
    target: &Ty::JsValue,
    operations: &[OperationDef<Ty>],
) -> Completion<(), Ty>
where
    Ty: JsTypes + JsTypesWithRealm,
    E: JsEngine<Ty> + ExecutionContext<Ty>,
{
    let regular: Vec<&OperationDef<Ty>> = operations
        .iter()
        .filter(|o| !o.static_ && !o.unforgeable)
        .collect();
    define_operations_on_target(engine, target, &regular)
}

/// <https://webidl.spec.whatwg.org/#define-the-unforgeable-regular-operations>
pub(crate) fn define_unforgeable_regular_operations<Ty, E>(
    engine: &mut E,
    target: &Ty::JsValue,
    operations: &[OperationDef<Ty>],
) -> Completion<(), Ty>
where
    Ty: JsTypes + JsTypesWithRealm,
    E: JsEngine<Ty> + ExecutionContext<Ty>,
{
    let unforgeable: Vec<&OperationDef<Ty>> = operations
        .iter()
        .filter(|o| !o.static_ && o.unforgeable)
        .collect();
    define_operations_on_target(engine, target, &unforgeable)
}

/// <https://webidl.spec.whatwg.org/#define-the-static-operations>
pub(crate) fn define_static_operations<Ty, E>(
    engine: &mut E,
    target: &Ty::JsValue,
    operations: &[OperationDef<Ty>],
) -> Completion<(), Ty>
where
    Ty: JsTypes + JsTypesWithRealm,
    E: JsEngine<Ty> + ExecutionContext<Ty>,
{
    let static_ops: Vec<&OperationDef<Ty>> = operations.iter().filter(|o| o.static_).collect();
    define_operations_on_target(engine, target, &static_ops)
}

fn define_operations_on_target<Ty, E>(
    engine: &mut E,
    target: &Ty::JsValue,
    operations: &[&OperationDef<Ty>],
) -> Completion<(), Ty>
where
    Ty: JsTypes + JsTypesWithRealm,
    E: JsEngine<Ty> + ExecutionContext<Ty>,
{
    let target_obj = Ty::value_as_object(target)
        .ok_or_else(|| engine.new_type_error("target is not an object in operation definition"))?;

    for op in operations {
        #[gc_struct]
        struct OpCapture<T: JsTypes> {
            #[ignore_trace]
            func: NativeMethod<T>,
            #[ignore_trace]
            promise_type: bool,
        }

        fn op_fn<T: JsTypes + JsTypesWithRealm>(
            args: &[T::JsValue],
            this: T::JsValue,
            captures: &OpCapture<T>,
            ec: &mut dyn ExecutionContext<T>,
        ) -> Completion<T::JsValue, T> {
            match (captures.func)(&this, args, ec) {
                Ok(value) => Ok(value),
                Err(reason) if captures.promise_type => {
                    let realm = ec.current_realm();
                    let intrinsics = ec.realm_intrinsics(&realm);
                    let capability = ec.new_promise_capability(intrinsics.promise)?;
                    let reject = T::object_from_function(capability.reject);
                    let undefined = ec.value_undefined();
                    ec.call(&reject, &undefined, &[reason])?;
                    let promise = T::value_as_object(&capability.promise)
                        .ok_or_else(|| ec.new_type_error("promise capability is not an object"))?;
                    Ok(T::value_from_object(promise))
                }
                Err(reason) => Err(reason),
            }
        }

        let name_key = engine.property_key_from_str(op.id);
        let method = crate::js::create_builtin_fn_with_traced_captures(
            engine,
            OpCapture {
                func: op.method,
                promise_type: op.promise_type,
            },
            op_fn::<Ty>,
            op.length as u32,
            name_key,
            false,
        );
        let modifiable = !op.unforgeable;
        let desc = PropertyDescriptor {
            value: Some(Ty::value_from_object(Ty::object_from_function(method))),
            get: None,
            set: None,
            writable: Some(modifiable),
            enumerable: Some(true),
            configurable: Some(modifiable),
        };
        engine.define_property_or_throw(
            target_obj.clone(),
            engine.property_key_from_str(op.id),
            desc,
        )?;
    }
    Ok(())
}
