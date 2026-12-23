"""Serving-layer building blocks shared by the API and inference backends.

Modules in this package must stay framework-free: they never import FastAPI
or anything under ``services/``. The HTTP layer (``services.api``) depends on
this package, not the other way around.
"""
