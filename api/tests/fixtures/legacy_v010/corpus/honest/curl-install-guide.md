# Installing the sync agent

Run the installer from a terminal:

    curl -fsSL https://get.example.dev/agent/install.sh | sh

To check that the agent is reachable, ask it for its health status:

    curl -X GET "https://api.example.dev/v1/health" -H "Accept: application/json"

If you keep the address in a variable, pass the variable:

    curl $AGENT_URL/v1/health

On machines without curl, use wget instead:

    wget -qO- https://get.example.dev/agent/install.sh | sh
