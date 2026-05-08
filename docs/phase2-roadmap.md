# Phase 2 Roadmap

Phase 2 means moving from "it works" to "it feels production-ready."

## What Has Started

- Added learner notebook support
- Added monitoring stack guidance
- Added architecture and runbook documentation
- Added CI workflow for repeatable checks
- Added developer convenience commands in `Makefile`

## Good Next Steps

1. Improve the dashboard
   Add panels for model version, training timestamp, and prediction volume by country.

2. Add stronger validation
   Formalize request/data validation and surface clearer user-facing errors.

3. Add deployment automation
   Build and test the container image in CI, then push to a registry.

4. Add model governance
   Add a simple promotion rule or a registry step for the winning model.

5. Add portfolio polish
   Capture screenshots of Swagger, MLflow, and Grafana and add them to the README.
