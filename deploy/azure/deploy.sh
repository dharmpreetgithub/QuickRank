#!/usr/bin/env bash
# Deploys the CI-tested image to Azure Container Apps (consumption plan). Called by .github/workflows/ci.yml
# after `azure/login`. Inputs: IMAGE, SUB (subscription id). Writes `url=` to $GITHUB_OUTPUT.
#
# Cost guard rails, in order:
#   1. refuse unless the subscription is an Azure for Students offer with its spending limit on
#      (no payment method: when the credit runs out Azure disables the subscription instead of billing);
#   2. one app, min 0 / max 1 replica, 2.5 vCPU / 5 GiB, so idle costs nothing and the burn rate is capped;
#   3. no Log Analytics workspace (logs-destination none) and no container registry (image is on GHCR).
set -euo pipefail
RG=${QR_AZ_RG:-quickrank-rg}
ENV_NAME=${QR_AZ_ENV:-quickrank-env}
APP=${QR_AZ_APP:-quickrank}
LOC=${QR_AZ_LOCATION:-centralindia}

pol=$(az rest --method get --url "https://management.azure.com/subscriptions?api-version=2022-12-01" \
      --query "value[?subscriptionId=='$SUB'].subscriptionPolicies | [0]" -o json)
quota=$(python3 -c 'import sys,json;print((json.loads(sys.argv[1]) or {}).get("quotaId",""))' "$pol")
spend=$(python3 -c 'import sys,json;print((json.loads(sys.argv[1]) or {}).get("spendingLimit",""))' "$pol")
echo "subscription offer: ${quota:-unknown}; spending limit: ${spend:-unknown}"
case "$quota" in
  AzureForStudents*) ;;
  *) echo "::error::Refusing to deploy: subscription offer is '${quota:-unknown}', not Azure for Students."; exit 1 ;;
esac
[ "$spend" = "On" ] || { echo "::error::Refusing to deploy: spending limit is '${spend:-unknown}', not On."; exit 1; }

az config set extension.use_dynamic_install=yes_without_prompt core.only_show_errors=true >/dev/null
az group show -n "$RG" --query name -o tsv >/dev/null \
  || { echo "::error::Resource group $RG not found or not accessible to the deploy identity."; exit 1; }

if ! az containerapp env show -n "$ENV_NAME" -g "$RG" --query name -o tsv >/dev/null 2>&1; then
  echo "creating Container Apps environment $ENV_NAME in $LOC (consumption, no log workspace)"
  az containerapp env create -n "$ENV_NAME" -g "$RG" -l "$LOC" --logs-destination none -o none
fi
ENV_ID=$(az containerapp env show -n "$ENV_NAME" -g "$RG" --query id -o tsv)

JWT=$(python3 -c "import secrets; print(secrets.token_urlsafe(48))")
echo "::add-mask::$JWT"
python3 - "$ENV_ID" "$IMAGE" "$LOC" "$JWT" > /tmp/app.yaml <<'PY'
import json, sys
env_id, image, loc, jwt = sys.argv[1:]
app = {
  "location": loc,
  "properties": {
    "managedEnvironmentId": env_id,
    "configuration": {
      "activeRevisionsMode": "Single",
      "ingress": {"external": True, "targetPort": 7860, "transport": "auto", "allowInsecure": False},
      "secrets": [{"name": "jwt-secret", "value": jwt}],
    },
    "template": {
      "containers": [{
        "name": "quickrank", "image": image,
        "resources": {"cpu": 2.5, "memory": "5Gi"},
        "env": [{"name": "QR_JWT_SECRET", "secretRef": "jwt-secret"}],
        "probes": [
          {"type": "Startup", "tcpSocket": {"port": 7860}, "initialDelaySeconds": 10, "periodSeconds": 20,
           "failureThreshold": 10},
          {"type": "Readiness", "httpGet": {"path": "/readyz", "port": 7860}, "periodSeconds": 10,
           "failureThreshold": 3},
          {"type": "Liveness", "httpGet": {"path": "/healthz", "port": 7860}, "periodSeconds": 30,
           "failureThreshold": 3},
        ],
      }],
      "scale": {"minReplicas": 0, "maxReplicas": 1,
                "rules": [{"name": "http", "http": {"metadata": {"concurrentRequests": "50"}}}]},
    },
  },
}
print(json.dumps(app))        # JSON is valid YAML
PY

if az containerapp show -n "$APP" -g "$RG" --query name -o tsv >/dev/null 2>&1; then
  echo "updating $APP to $IMAGE"
  az containerapp update -n "$APP" -g "$RG" --yaml /tmp/app.yaml -o none
else
  echo "creating $APP from $IMAGE"
  az containerapp create -n "$APP" -g "$RG" --yaml /tmp/app.yaml -o none
fi
rm -f /tmp/app.yaml

FQDN=$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)
az containerapp show -n "$APP" -g "$RG" \
  --query "{revision:properties.latestRevisionName, cpu:properties.template.containers[0].resources.cpu, memory:properties.template.containers[0].resources.memory, minReplicas:properties.template.scale.minReplicas, maxReplicas:properties.template.scale.maxReplicas}" -o json
echo "url=https://$FQDN" >> "$GITHUB_OUTPUT"
echo "### Deployed to https://$FQDN" >> "$GITHUB_STEP_SUMMARY"
