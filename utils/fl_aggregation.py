import torch
import gc
import copy


def create_low_freq_mask(length, cutoff_ratio):
    """Create low-frequency binary mask."""
    mask = torch.zeros(length, dtype=torch.float32)
    cutoff = int(length * cutoff_ratio / 2)
    mask[:cutoff + 1] = 1.0
    if cutoff > 0:
        mask[-cutoff:] = 1.0
    return mask


def frequency_domain_aggregate(params_list, weights, cutoff_ratio):
    """Aggregate low-frequency components in frequency domain."""
    params = [p.to(torch.float32).view(-1) for p in params_list]
    device = params[0].device
    N = params[0].shape[0]

    mask = create_low_freq_mask(N, cutoff_ratio).to(device)
    agg_spectrum = torch.zeros(N, dtype=torch.complex64, device=device)

    for param, weight in zip(params, weights):
        spectrum = torch.fft.fft(param)
        agg_spectrum += weight * (mask * spectrum)

    return agg_spectrum, mask


def frequency_domain_reconstruct(agg_spectrum, mask, original_param):
    """Reconstruct: local high-freq + shared low-freq."""
    original_dtype = original_param.dtype
    original_shape = original_param.shape

    param = original_param.to(torch.float32).view(-1)
    local_spectrum = torch.fft.fft(param)
    new_spectrum = (1 - mask) * local_spectrum + agg_spectrum
    param_new = torch.fft.ifft(new_spectrum).real

    return param_new.view(original_shape).to(original_dtype)


def initialize_client_models(cfg, global_model, model_template):
    """Initialize client models from global model."""
    with torch.no_grad():
        for key, param in global_model.state_dict().items():
            if key in model_template.state_dict():
                model_template.state_dict()[key].copy_(param)

        client_models = []
        for _ in range(cfg.client_num):
            client_models.append(copy.deepcopy(model_template))

    return client_models


def _aggregate_codebook(client_models, device, get_model):

    ref_cb = get_model(client_models[0]).codebook

    delta_N_sum = torch.zeros_like(ref_cb.round_delta_N, device=device)
    delta_m_sum = torch.zeros_like(ref_cb.round_delta_m, device=device)
    for model in client_models:
        cb = get_model(model).codebook
        delta_N_sum += cb.round_delta_N.to(device)
        delta_m_sum += cb.round_delta_m.to(device)

    ref_cb.apply_server_ema_update(delta_N_sum, delta_m_sum)

    global_N = ref_cb.ema_cluster_size
    global_m = ref_cb.ema_w
    global_e = ref_cb.embedding.weight.data
    for model in client_models:
        cb = get_model(model).codebook
        cb.ema_cluster_size.copy_(global_N)
        cb.ema_w.copy_(global_m)
        cb.embedding.weight.data.copy_(global_e)
        cb.round_delta_N.zero_()
        cb.round_delta_m.zero_()


def modality_aware_aggregation(cfg, global_model, client_models, client_weights, epoch):
    """Modality-aware hierarchical aggregation with frequency-domain fusion
    and server-side codebook EMA."""
    with torch.no_grad():
        def get_model(m):
            return m.module if hasattr(m, 'module') else m

        def get_state_dict(m):
            return get_model(m).state_dict()

        device = torch.device(f'cuda:{cfg.local_rank}')

        progress = epoch / cfg.epochs
        cutoff_global = cfg.fft_cutoff_base + cfg.fft_cutoff_global_ratio * progress
        cutoff_local = cfg.fft_cutoff_base + cfg.fft_cutoff_local_ratio * progress

        _aggregate_codebook(client_models, device, get_model)

        for key, param in global_model.state_dict().items():
            param = param.to(device)

            if 'codebook' in key:
                continue

            if 'global_branch' in key or 'global_seg_decoder' in key:
                params_list = [
                    get_state_dict(client_models[i])[key].to(device)
                    for i in range(len(client_models))
                ]

                agg_spectrum, mask = frequency_domain_aggregate(
                    params_list, client_weights, cutoff_global
                )

                for client_idx in range(len(client_models)):
                    client_state = get_state_dict(client_models[client_idx])
                    client_param = client_state[key].to(device)
                    new_param = frequency_domain_reconstruct(
                        agg_spectrum, mask, client_param
                    )
                    client_state[key].copy_(new_param)

            elif 'local_branch' in key:
                if epoch >= cfg.warmup_epochs:
                    for modality_id in [0, 1]:
                        client_indices = [
                            i for i, m in enumerate(cfg.modality_group)
                            if m == modality_id
                        ]
                        if not client_indices:
                            continue

                        modality_weights = [client_weights[i] for i in client_indices]
                        weight_sum = sum(modality_weights)
                        normalized_weights = [w / weight_sum for w in modality_weights]

                        params_list = [
                            get_state_dict(client_models[i])[key].to(device)
                            for i in client_indices
                        ]

                        agg_spectrum, mask = frequency_domain_aggregate(
                            params_list, normalized_weights, cutoff_local
                        )

                        for client_idx in client_indices:
                            client_state = get_state_dict(client_models[client_idx])
                            client_param = client_state[key].to(device)
                            new_param = frequency_domain_reconstruct(
                                agg_spectrum, mask, client_param
                            )
                            client_state[key].copy_(new_param)

        torch.cuda.empty_cache()
        gc.collect()

    return global_model, client_models