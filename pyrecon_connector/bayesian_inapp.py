"""PyReconstruct adapter. Torch and the numerical engine load only in the child."""
def run_bayesian_tracking_on_series(series, start_sec, end_sec, prefix="bt_cell_", model_path=None,
                                    train_epochs=20, motion_threshold=200., source_prefix="", source_group="",
                                    apply_feedback=True, return_details=False, compute=lambda fn: fn(), *,
                                    scope=None, compensate=True, states=None, publish=None):
    from .tracking_series import run_tracking
    return run_tracking(series, start_sec, end_sec, "bayesian", prefix, source_prefix, source_group,
                        apply_feedback, return_details, compute, scope=scope, compensate=compensate, states=states,
                        model_path=str(model_path) if model_path else None, motion_threshold=motion_threshold,
                        train_epochs=train_epochs, publish=publish)
