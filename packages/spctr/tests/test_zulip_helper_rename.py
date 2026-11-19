"""Direct-bead cage — spc-1019 (rename the misleading Zulip helper names).

Pure rename, so this file pins only what the rename contract adds. The
behavior the two helpers carry stays caged where it always was
(``test_zulip_config_credentials.py``, ``test_zulip_channel_access.py``,
``test_zulip_routing_reload.py``); nothing here re-cages it.

- AC1: ``admits_stream_message`` and ``validate_channel_options_shape`` are
  the only spellings at both seams — the config module and the package —
  and no alias or shim for the old names survives anywhere they lived.
- AC2: both docstrings state current semantics (an empty ``channels`` list
  admits every delivered channel; the startup validator guards shape and
  decides no routing) and neither calls its own name historical.
"""
from __future__ import annotations

import inspect

import pytest

import spctr.interfaces.zulip as zulip_pkg
from spctr.interfaces.zulip import (
    admits_direct_message,
    admits_stream_message,
    validate_channel_options_shape,
)
from spctr.interfaces.zulip import config as config_module
from spctr.interfaces.zulip.config import ZulipConfig

#: The names this bead retires: the predicate admitted every delivered
#: channel once ``channels`` went empty, and the validator checks option
#: shapes, not routing.
RETIRED_NAMES = (
    "is_configured_no_area_channel",
    "validate_no_area_only_routing",
)

DIEGO_ID = 8
CHANNEL = 42
ZULIPRC = "/tmp/spc-1019-unused.zuliprc"  # never read: no credentials here


def _malformed_channels_config() -> ZulipConfig:
    """A config whose ``channels`` list bypassed the strict schema.

    Built with ``model_construct`` so the guard under test is the startup
    validator alone, proving its name (a shape check) matches its body.
    """
    return ZulipConfig.model_construct(
        zuliprc=ZULIPRC, users=[], channels=[str(CHANNEL)], channel_areas={}
    )


class TestAc1OnlyTheNewSpellings:
    @pytest.mark.parametrize(
        ("new_name", "target"),
        [
            ("admits_stream_message", admits_stream_message),
            ("validate_channel_options_shape", validate_channel_options_shape),
        ],
    )
    def test_one_object_answers_at_both_seams(self, new_name, target):
        """AC1: the package seam re-exports the config module's object under
        the new name — one implementation, never a wrapper."""
        assert getattr(config_module, new_name) is target
        assert getattr(zulip_pkg, new_name) is target
        assert new_name in zulip_pkg.__all__

    @pytest.mark.parametrize("retired_name", RETIRED_NAMES)
    def test_retired_names_leave_no_alias_or_shim(self, retired_name):
        """AC1: nothing defines, exports or mentions the retired names."""
        assert not hasattr(config_module, retired_name)
        assert not hasattr(zulip_pkg, retired_name)
        assert retired_name not in zulip_pkg.__all__
        for module in (config_module, zulip_pkg):
            assert retired_name not in inspect.getsource(module)

    def test_stream_front_door_is_paired_with_the_direct_one(self):
        """The naming contract the rename sets: one ``admits_*`` front door
        per interface mode over the shared human/bot core."""
        assert callable(admits_stream_message)
        assert callable(admits_direct_message)
        assert admits_stream_message is not admits_direct_message

    def test_validator_name_promises_exactly_its_shape_check(self):
        """AC1 as behavior evidence: the new name promises a shape guard, and
        the body still rejects a non-integer channel ID (spc-1012 AC3
        equality: this raises before the rename too)."""
        with pytest.raises(ValueError, match="integer channel ID"):
            validate_channel_options_shape(_malformed_channels_config())


class TestAc2DocstringsStateCurrentSemantics:
    def test_stream_admission_docstring_states_the_channel_list_rule(self):
        """AC2: the admission docstring says an empty ``channels`` list
        admits every delivered channel and drops the historical-name note."""
        doc = " ".join((admits_stream_message.__doc__ or "").split())
        assert "every delivered channel" in doc
        assert "historical" not in doc.lower()

    def test_validator_docstring_states_a_shape_guard_not_routing(self):
        """AC2: the validator docstring says it guards shape and leaves
        routing elsewhere, and drops the historical-name note."""
        doc = " ".join((validate_channel_options_shape.__doc__ or "").split())
        assert "shape" in doc.lower()
        assert "routing" in doc.lower()
        assert "historical" not in doc.lower()
