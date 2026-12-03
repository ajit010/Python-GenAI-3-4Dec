import requests
import json
import sys


def get_ticket(ticket_id):

    url = (
        "https://jsonplaceholder.typicode.com"
        f"/todos/{ticket_id}"
    )

    response = requests.get(url, timeout=10)

    response.raise_for_status()

    return response.json()


def process_ticket(data):

    return {
        "ticket_id": data["id"],
        "assigned_user": data["userId"],
        "description": data["title"],
        "status": (
            "RESOLVED"
            if data["completed"]
            else "OPEN"
        )
    }


if __name__ == "__main__":

    try:

        ticket_id = (
            int(sys.argv[1])
            if len(sys.argv) > 1
            else 1
        )

        data = get_ticket(ticket_id)

        ticket = process_ticket(data)

        print(json.dumps(ticket, indent=4))

    except requests.exceptions.Timeout:

        print("ERROR: API request timed out.")

    except requests.exceptions.ConnectionError:

        print("ERROR: Unable to connect to API.")

    except requests.exceptions.HTTPError as error:

        print(
            f"ERROR: API returned HTTP "
            f"{error.response.status_code}"
        )

    except requests.exceptions.RequestException:

        print("ERROR: API request failed.")

    except (ValueError, KeyError):

        print("ERROR: Invalid input or API response.")