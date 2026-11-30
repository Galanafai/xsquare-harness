"""Stacked-cups pyramid pipeline: stage supervisor, vision check, gray-out, best-of-N.

Wall-X is the only thing that moves the arms. Everything here only chooses the
instruction text, which reply is forwarded, what the model sees, and when a step
counts as done. See demos/cups/README.md.
"""
