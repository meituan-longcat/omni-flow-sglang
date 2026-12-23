"""Optional shared-weight delegation over the native loader construction steps.

The selected adapter owns external storage. Without one, upstream loading is
unchanged and does not import the external framework.
"""
import json

def load_model(loader, model_config, target_device, quant_config, *, local_load):
    """Share loader orchestration while preserving the caller's local load hook."""
    from sglang.srt.model_loader.loader import DefaultModelLoader, _initialize_model

    # A loader may project a checkpoint subtree onto ordinary module FQNs.
    # Such tensors must not alias a different subtree merely because their
    # local names and shapes coincide. The model declares source semantics;
    # the shared loader owns the identity mechanism for every caller.
    from sglang.srt.model_loader.utils import get_model_architecture
    model_class, _ = get_model_architecture(model_config)
    namespace = getattr(model_class, 'checkpoint_weight_namespace', '')
    if not isinstance(namespace, str) or len(namespace) > 256:
        raise ValueError('invalid checkpoint weight namespace')
    weight_root = (model_config.model_path if not namespace else
                   json.dumps([model_config.model_path, namespace], separators=(',', ':')))

    def build_model():
        with target_device:
            return _initialize_model(model_config, loader.load_config, quant_config)

    from sglang.srt.mem_cache.request_cache import RequestCache
    shared_load = getattr(RequestCache, 'load_shared_weights_model', None)
    model = None
    if shared_load is not None:
        model = shared_load(
            weight_root=weight_root, target_device=target_device,
            build_model=build_model,
            load_weights=lambda model: DefaultModelLoader.load_weights_only(
                model, loader._get_all_weights(model_config, model), target_device),
            postprocess=lambda model: DefaultModelLoader.postprocess_weights(model, target_device),
        )
    if model is None:
        model = build_model()
        local_load(model, loader._get_all_weights(model_config, model), target_device)
    return model
