"""
Phase 3: Cluster Interactions into Events.

Merges temporally overlapping significant interactions into InteractionEvents
using interval merging with tolerance.
"""

from __future__ import annotations

import logging

from config import INTERACTION_MERGE_GAP
from data_structures import InteractionEvent, InteractionSpan

logger = logging.getLogger(__name__)


def cluster_interactions(spans: list[InteractionSpan]) -> list[InteractionEvent]:
    """
    Cluster significant interaction spans into events via interval merging.

    Only significant spans are considered. Spans within INTERACTION_MERGE_GAP
    of an existing event are merged into it.

    Returns sorted list of InteractionEvents.
    """
    # Filter to significant only
    sig_spans = [s for s in spans if s.is_significant]
    if not sig_spans:
        logger.info("No significant interactions to cluster")
        return []

    # Sort by start frame
    sig_spans.sort(key=lambda s: s.start_frame)

    events: list[InteractionEvent] = []

    # Initialize first event
    first = sig_spans[0]
    current = InteractionEvent(
        start_frame=first.start_frame,
        end_frame=first.end_frame,
        interactions=[first],
        participants={first.inst_a, first.inst_b},
        class_set={first.class_a, first.class_b},
    )

    for span in sig_spans[1:]:
        if span.start_frame <= current.end_frame + INTERACTION_MERGE_GAP:
            # Merge into current event
            current.end_frame = max(current.end_frame, span.end_frame)
            current.interactions.append(span)
            current.participants.update({span.inst_a, span.inst_b})
            current.class_set.update({span.class_a, span.class_b})
        else:
            # Finalize current, start new
            events.append(current)
            current = InteractionEvent(
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                interactions=[span],
                participants={span.inst_a, span.inst_b},
                class_set={span.class_a, span.class_b},
            )

    events.append(current)

    logger.info("Clustered %d significant spans into %d events",
                len(sig_spans), len(events))
    return events
