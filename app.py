from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("models/credit_card_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Convert phone number into FLAG_PHONE
    phone = request.form["PHONE_NUMBER"]

    if phone.strip() == "":
        flag_phone = 0
    else:
        flag_phone = 1

    # Convert email into FLAG_EMAIL
    email = request.form["EMAIL_ADDRESS"]

    if email.strip() == "":
        flag_email = 0
    else:
        flag_email = 1

    features = [[
        float(request.form["ID"]),
        float(request.form["CODE_GENDER"]),
        float(request.form["FLAG_OWN_CAR"]),
        float(request.form["FLAG_OWN_REALTY"]),
        float(request.form["CNT_CHILDREN"]),
        float(request.form["AMT_INCOME_TOTAL"]),
        float(request.form["NAME_INCOME_TYPE"]),
        float(request.form["NAME_EDUCATION_TYPE"]),
        float(request.form["NAME_FAMILY_STATUS"]),
        float(request.form["NAME_HOUSING_TYPE"]),
        float(request.form["DAYS_BIRTH"]),
        float(request.form["DAYS_EMPLOYED"]),
        1,                       # FLAG_MOBIL
        float(request.form["FLAG_WORK_PHONE"]),
        flag_phone,
        flag_email,
        float(request.form["OCCUPATION_TYPE"]),
        float(request.form["CNT_FAM_MEMBERS"]),
        float(request.form["MONTHS_BALANCE"]),
        float(request.form["STATUS"])
    ]]

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Credit Card Approved ✅"
    else:
        result = "Credit Card Rejected ❌"

    return render_template("result.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)