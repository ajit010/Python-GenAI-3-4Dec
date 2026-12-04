APPLICATIONS = {

    "inventory-api": {
        "status": "UNHEALTHY",
        "ready_replicas": 0,
        "desired_replicas": 2
    },

    "payment-api": {
        "status": "HEALTHY",
        "ready_replicas": 3,
        "desired_replicas": 3
    },

    "catalog-api": {
        "status": "DEGRADED",
        "ready_replicas": 1,
        "desired_replicas": 2
    }
}


def get_application_health(application):

    application = application.strip().lower()

    if application not in APPLICATIONS:

        raise ValueError(
            "Unknown or unsupported application."
        )

    return {

        "application": application,

        **APPLICATIONS[application],

        "data_source": "simulated-monitoring"
    }


HEALTH_TOOL = {

    "type": "function",

    "function": {

        "name": "get_application_health",

        "description": (
            "Retrieve simulated current health status "
            "for an approved enterprise application."
        ),

        "parameters": {

            "type": "object",

            "properties": {

                "application": {

                    "type": "string",

                    "enum": [
                        "inventory-api",
                        "payment-api",
                        "catalog-api"
                    ]
                }
            },

            "required": ["application"],

            "additionalProperties": False
        }
    }
}