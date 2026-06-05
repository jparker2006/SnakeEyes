"""Model providers: the thin transport that turns a prompt into reply text.

``MockProvider`` is deterministic and offline (drives tests + ``--dry-run``);
``OpenRouterProvider`` is the real network path. Both satisfy the same
:class:`~snake_eyes.agents.providers.base.Provider` protocol.
"""
