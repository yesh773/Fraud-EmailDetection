import joblib

model = joblib.load(
    "model/spam_model.pkl"
)
while True:

    message = input(
        "\nEnter message (or type exit): "
    )

    if message.lower() == "exit":
        break


    prediction = model.predict([message])


    if prediction[0] == 1:

        print("🚨 SPAM MESSAGE")

    else:

        print("✅ NOT SPAM")