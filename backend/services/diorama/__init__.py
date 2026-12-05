# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Modular GPU neural diorama pipeline package."""

from backend.services.diorama.common import NeuralDioramaMetrics, NeuralDioramaResult
from backend.services.diorama.orchestrator import run_neural_diorama_pipeline

__all__ = ["NeuralDioramaMetrics", "NeuralDioramaResult", "run_neural_diorama_pipeline"]
