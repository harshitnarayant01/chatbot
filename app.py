import os

from flask import Flask, render_template, request, jsonify

from dotenv import load_dotenv

from openai import AzureOpenAI

load_dotenv()

app = Flask(__name__)

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")

AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")

AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

if not all([AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION]):

    raise ValueError("Missing one or more required environment variables. Check your .env file.")

client = AzureOpenAI(

    azure_endpoint=AZURE_OPENAI_ENDPOINT,

    api_key=AZURE_OPENAI_KEY,

    api_version=AZURE_OPENAI_API_VERSION,

)

@app.get("/")

def home():

    return render_template("index.html")

@app.post("/chat")

def chat():

    data = request.get_json(force=True)

    user_message = data.get("message", "").strip()

    if not user_message:

        return jsonify({"error": "Empty message"}), 400

    try:

        response = client.chat.completions.create(

            model=AZURE_OPENAI_DEPLOYMENT,  # <-- deployment name (not model name)

            messages=[

                {"role": "system", "content": "You are a helpful assistant."},

                {"role": "user", "content": user_message}

            ],

            temperature=0.7,

            max_tokens=400

        )

        bot_reply = response.choices[0].message.content

        return jsonify({"reply": bot_reply})

    except Exception as e:

        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":

    # Local only

    app.run(host="0.0.0.0", port=5000, debug=True)