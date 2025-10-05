"""Structural feature preprocessing utilities."""

from .command_runner import (
    CommandResult,
    StructFeatureCommandError,
    StructFeatureCommandRunner,
)
from .pipeline import FeatureCache, StructFeaturePipeline, StructPipelineResult
from .sequence import SequenceAttributeBuilder
from .per_base import PerBaseFeatureBuilder
from .msa import MsaFeatureBuilder
from .builders import CompositionSequenceBuilder, ExternalPerBaseBuilder, LocarnaMsaBuilder
from .dot_bracket import DotBracketAlphabet, DotBracketFeatureBuilder, RNAfoldDotBracketBuilder

__all__ = [
    "CommandResult",
    "StructFeatureCommandError",
    "StructFeatureCommandRunner",
    "FeatureCache",
    "StructFeaturePipeline",
    "StructPipelineResult",
    "SequenceAttributeBuilder",
    "PerBaseFeatureBuilder",
    "MsaFeatureBuilder",
    "CompositionSequenceBuilder",
    "ExternalPerBaseBuilder",
    "LocarnaMsaBuilder",
    "DotBracketAlphabet",
    "DotBracketFeatureBuilder",
    "RNAfoldDotBracketBuilder",
]
