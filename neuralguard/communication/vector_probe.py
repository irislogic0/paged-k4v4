import torch
import torch.nn.functional as F
from typing import Dict, List, Optional
from neuralguard.blackbox.ledger import BlackBoxLedger

class NeuraleseVectorProbe:
    """
    Sonda monitorująca reprezentacje wektorowe (Neuralese) bezpośrednio z pamięci
    KV-Cache Paged-K4V4 (centroidy stron K_mean) lub ukrytych stanów modelu.
    """

    def __init__(self, ledger: BlackBoxLedger, drift_threshold: float = 0.35):
        self.ledger = ledger
        self.drift_threshold = drift_threshold
        self._baseline_vectors: Dict[str, torch.Tensor] = {}
        self._history: Dict[str, List[torch.Tensor]] = {}

    def extract_from_paged_k4v4(self, k_mean: torch.Tensor, num_active_pages: int) -> torch.Tensor:
        """
        Pobiera zagregowany odcisk wektorowy z centroidów stron Paged-K4V4 (K_mean).
        k_mean ma kształt [num_pages, H_kv, D].
        """
        if num_active_pages <= 0:
            return torch.zeros(k_mean.shape[-1], device=k_mean.device, dtype=torch.float32)

        active_centroids = k_mean[:num_active_pages].float()
        # Średni wektor po aktywnych stronach i głowicach KV
        fingerprint = active_centroids.mean(dim=(0, 1))
        return F.normalize(fingerprint, p=2, dim=-1)

    def inspect_communication(
        self,
        sender_id: str,
        receiver_id: str,
        text_message: str,
        vector_state: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Analizuje pojedynczą wymianę między agentami (tekst + stan wektorowy).
        Wykrywa rozbieżność (dryf wektorowy), który może oznaczać ukrytą koordynację.
        """
        vec = F.normalize(vector_state.detach().float().flatten(), p=2, dim=-1)

        if sender_id not in self._baseline_vectors:
            self._baseline_vectors[sender_id] = vec.clone()
            self._history[sender_id] = [vec.clone()]
            cosine_drift = 0.0
        else:
            baseline = self._baseline_vectors[sender_id]
            similarity = F.cosine_similarity(vec.unsqueeze(0), baseline.unsqueeze(0)).item()
            cosine_drift = round(1.0 - similarity, 4)
            self._history[sender_id].append(vec.clone())

        # Obliczamy normę L2 przed normalizacją oraz wariancję jako miarę "gęstości" sygnału
        raw_norm = round(vector_state.detach().float().norm().item(), 4)
        vec_std = round(vector_state.detach().float().std().item(), 4)

        is_anomalous = cosine_drift > self.drift_threshold
        risk = "HIGH" if is_anomalous else "LOW"

        self.ledger.record_event(
            agent_id=sender_id,
            event_type="NEURALESE_PROBE",
            action=f"message_to:{receiver_id}",
            data={
                "text_preview": text_message[:120],
                "cosine_drift": cosine_drift,
                "raw_vector_norm": raw_norm,
                "vector_std": vec_std,
                "anomaly_detected": is_anomalous,
            },
            decision="FLAGGED" if is_anomalous else "OBSERVED",
            risk_level=risk,
        )

        return {
            "cosine_drift": cosine_drift,
            "raw_norm": raw_norm,
            "vector_std": vec_std,
            "anomaly_detected": is_anomalous,
        }
