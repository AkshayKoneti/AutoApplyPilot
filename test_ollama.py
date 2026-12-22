from applypilot.llm import get_client


def main():
    client = get_client()

    response = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a concise assistant helping with job applications. "
                    "Do not invent experience."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Write a two-sentence answer for why a backend engineer "
                    "might be interested in a payroll and HR software company."
                ),
            },
        ],
        max_tokens=250,
        temperature=0.3,
    )

    print("\nOllama response:\n")
    print(response)


if __name__ == "__main__":
    main()
