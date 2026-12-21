
import streamlit as st
import joblib
import pandas as pd
import re

from database import create_tables


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Fake Job Detection",
    page_icon="🔍",
    layout="wide"
)


# ==========================================
# 2. DATABASE AND MODEL
# ==========================================

create_tables()

model = joblib.load("models/hybrid_fake_job_model.pkl")

threshold = joblib.load(
    "models/hybrid_fake_job_threshold.pkl"
)


# ==========================================
# 3. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ==========================================
# 4. CONVERT YES / NO VALUES
# ==========================================

def convert_binary(value):

    if value == "Yes":
        return 1

    elif value == "No":
        return 0

    return None


# ==========================================
# 5. CATEGORY-WISE JOB ANALYSIS
# ==========================================

def analyze_job(
    title,
    company,
    company_profile,
    description,
    requirements,
    benefits,
    employment_type,
    required_experience,
    required_education,
    industry,
    function,
    telecommuting,
    has_company_logo,
    has_questions
):

    full_text = " ".join([
        title,
        company,
        company_profile,
        description,
        requirements,
        benefits,
        industry,
        function
    ]).lower()

    categories = []

    def add_category(category, status, reason):

        categories.append({
            "category": category,
            "status": status,
            "reason": reason
        })

    # 1. Payment requests

    payment_words = [
        "registration fee",
        "processing fee",
        "pay money",
        "payment required",
        "security deposit",
        "training fee",
        "application fee",
        "pay to get job"
    ]

    found_payment = [
        word for word in payment_words
        if word in full_text
    ]

    if found_payment:

        add_category(
            "Payment Request",
            "Warning",
            "Payment-related wording detected: "
            + ", ".join(found_payment)
        )

    else:

        add_category(
            "Payment Request",
            "No warning found",
            "No common applicant-payment phrases were detected."
        )

    # 2. Unrealistic salary claims

    salary_words = [
        "guaranteed income",
        "earn ₹",
        "earn rs",
        "earn per day",
        "very high salary",
        "easy money",
        "instant income",
        "guaranteed salary"
    ]

    found_salary = [
        word for word in salary_words
        if word in full_text
    ]

    if found_salary:

        add_category(
            "Salary Claims",
            "Warning",
            "Potentially unrealistic income claims detected: "
            + ", ".join(found_salary)
        )

    else:

        add_category(
            "Salary Claims",
            "No warning found",
            "No listed unrealistic-income phrases were detected."
        )

    # 3. Urgent hiring pressure

    urgency_words = [
        "apply immediately",
        "limited vacancies",
        "urgent hiring",
        "act now",
        "join immediately",
        "limited seats"
    ]

    found_urgency = [
        word for word in urgency_words
        if word in full_text
    ]

    if found_urgency:

        add_category(
            "Urgent Hiring Pressure",
            "Warning",
            "Urgency-related wording detected: "
            + ", ".join(found_urgency)
        )

    else:

        add_category(
            "Urgent Hiring Pressure",
            "No warning found",
            "No common urgency phrases were detected."
        )

    # 4. Selection process

    selection_words = [
        "no interview",
        "guaranteed job selection",
        "no selection process",
        "direct selection without interview"
    ]

    found_selection = [
        word for word in selection_words
        if word in full_text
    ]

    if found_selection:

        add_category(
            "Selection Process",
            "Warning",
            "The posting contains unusual selection claims: "
            + ", ".join(found_selection)
        )

    else:

        add_category(
            "Selection Process",
            "Needs verification",
            "Verify the employer's interview and recruitment process."
        )

    # 5. Company information

    if not company.strip():

        add_category(
            "Company Information",
            "Warning",
            "Company name has not been provided."
        )

    elif not company_profile.strip():

        add_category(
            "Company Information",
            "Needs verification",
            "Company name is provided, but its profile is missing."
        )

    else:

        add_category(
            "Company Information",
            "Information provided",
            "Company details were entered but have not been independently verified."
        )

    # 6. Job requirements

    if not requirements.strip():

        add_category(
            "Job Requirements",
            "Needs verification",
            "Specific qualifications and required skills are missing."
        )

    else:

        add_category(
            "Job Requirements",
            "Information provided",
            "Job requirements are available for review."
        )

    # 7. Job description

    if len(description.strip()) < 100:

        add_category(
            "Job Description",
            "Needs verification",
            "The job description is short. More information is needed."
        )

    else:

        add_category(
            "Job Description",
            "Information provided",
            "A detailed description is available for analysis."
        )

    # 8. Employment details

    if employment_type == "Unknown":

        add_category(
            "Employment Type",
            "Needs verification",
            "Employment type has not been specified."
        )

    else:

        add_category(
            "Employment Type",
            "Information provided",
            f"Employment type: {employment_type}."
        )

    # 9. Experience

    if required_experience == "Unknown":

        add_category(
            "Experience",
            "Needs verification",
            "Required experience has not been specified."
        )

    else:

        add_category(
            "Experience",
            "Information provided",
            f"Required experience: {required_experience}."
        )

    # 10. Education

    if required_education == "Unknown":

        add_category(
            "Education",
            "Needs verification",
            "Educational qualifications have not been specified."
        )

    else:

        add_category(
            "Education",
            "Information provided",
            f"Required education: {required_education}."
        )

    # 11. Remote work

    if telecommuting == "Yes":

        add_category(
            "Remote Work",
            "Information provided",
            "The posting indicates remote work. Verify the employer and work arrangement."
        )

    elif telecommuting == "Unknown":

        add_category(
            "Remote Work",
            "Needs verification",
            "Remote-work information has not been specified."
        )

    else:

        add_category(
            "Remote Work",
            "Information provided",
            "The posting indicates that the job is not remote."
        )

    # 12. Company logo

    if has_company_logo == "No":

        add_category(
            "Company Branding",
            "Needs verification",
            "No company logo was reported. This alone does not prove fraud."
        )

    elif has_company_logo == "Unknown":

        add_category(
            "Company Branding",
            "Needs verification",
            "Logo availability has not been specified."
        )

    else:

        add_category(
            "Company Branding",
            "Information provided",
            "A company logo is reported. A logo alone does not verify authenticity."
        )

    # 13. Screening questions

    if has_questions == "Yes":

        add_category(
            "Screening Questions",
            "Information provided",
            "Screening questions are reported."
        )

    elif has_questions == "No":

        add_category(
            "Screening Questions",
            "Information provided",
            "No screening questions were reported. This alone does not indicate fraud."
        )

    else:

        add_category(
            "Screening Questions",
            "Needs verification",
            "Screening-question information is unavailable."
        )

    return categories


# ==========================================
# 6. WEBSITE TITLE
# ==========================================

st.title("🔍 AI-Based Fake Job Detection System")

st.write(
    "Analyze job postings using a Hybrid Machine Learning "
    "Model and rule-based suspicious indicator detection."
)

st.info(
    "You can check a job without creating an account."
)


# ==========================================
# 7. JOB INPUT SECTION
# ==========================================

st.subheader("Enter Job Details")

input_method = st.radio(
    "Choose input method",
    [
        "Enter Job Details",
        "Paste Job Description"
    ],
    horizontal=True
)


if input_method == "Enter Job Details":

    title = st.text_input("Job Title")

    company = st.text_input("Company Name")

    company_profile = st.text_area(
        "Company Profile"
    )

    description = st.text_area(
        "Job Description"
    )

    requirements = st.text_area(
        "Job Requirements"
    )

    benefits = st.text_area(
        "Job Benefits"
    )

else:

    title = st.text_input(
        "Job Title (Optional)"
    )

    company = st.text_input(
        "Company Name (Optional)"
    )

    pasted_description = st.text_area(
        "Paste the complete job posting here",
        height=250
    )

    company_profile = ""

    description = pasted_description

    requirements = ""

    benefits = ""


# ==========================================
# 8. ADDITIONAL JOB INFORMATION
# ==========================================

st.subheader("Additional Job Information")

employment_type = st.selectbox(
    "Employment Type",
    [
        "Unknown",
        "Full-time",
        "Part-time",
        "Contract",
        "Temporary",
        "Other"
    ]
)

required_experience = st.selectbox(
    "Required Experience",
    [
        "Unknown",
        "Internship",
        "Entry level",
        "Associate",
        "Mid-Senior level",
        "Director",
        "Executive"
    ]
)

required_education = st.selectbox(
    "Required Education",
    [
        "Unknown",
        "High School or equivalent",
        "Associate Degree",
        "Bachelor's Degree",
        "Master's Degree",
        "Doctorate",
        "Professional"
    ]
)

industry = st.text_input(
    "Industry (Optional)"
)

function = st.text_input(
    "Job Function (Optional)"
)

telecommuting = st.selectbox(
    "Remote Work",
    [
        "Unknown",
        "Yes",
        "No"
    ]
)

has_company_logo = st.selectbox(
    "Company Logo Available?",
    [
        "Unknown",
        "Yes",
        "No"
    ]
)

has_questions = st.selectbox(
    "Screening Questions Available?",
    [
        "Unknown",
        "Yes",
        "No"
    ]
)


# ==========================================
# 9. DETECTION PROCESS
# ==========================================

if st.button(
    "🔍 Check Job",
    type="primary"
):

    if not description.strip():

        st.warning(
            "Please enter the job description."
        )

    else:

        job_text = " ".join([
            title,
            company_profile,
            description,
            requirements,
            benefits
        ])

        job_text = clean_text(job_text)

        input_data = pd.DataFrame([{
            "job_text": job_text,
            "employment_type": employment_type,
            "required_experience": required_experience,
            "required_education": required_education,
            "industry": industry.strip() if industry.strip() else "Unknown",
            "function": function.strip() if function.strip() else "Unknown",
            "telecommuting": convert_binary(telecommuting),
            "has_company_logo": convert_binary(has_company_logo),
            "has_questions": convert_binary(has_questions)
        }])

        # ML prediction

        probabilities = model.predict_proba(
            input_data
        )[0]

        fake_index = list(
            model.classes_
        ).index(1)

        fake_probability = probabilities[fake_index]

        prediction = int(
            fake_probability >= threshold
        )

        # ==================================
        # 10. DETECTION RESULT
        # ==================================

        st.divider()

        st.subheader("📊 Detection Result")

        if prediction == 1:

            st.error(
                "⚠️ Potentially Fake Job Posting"
            )

        else:

            st.success(
                "✅ Potentially Genuine Job Posting"
            )

        st.metric(
            "Estimated Fake Job Probability",
            f"{fake_probability * 100:.2f}%"
        )

        st.progress(
            float(fake_probability)
        )

        st.caption(
            f"Classification threshold: {threshold:.2f}"
        )

        st.caption(
            "The ML probability is an estimate, not proof of fraud or authenticity."
        )

        # ==================================
        # 11. CATEGORY-WISE ANALYSIS
        # ==================================

        st.divider()

        st.subheader(
            "🔎 Category-wise Job Analysis"
        )

        analysis = analyze_job(
            title,
            company,
            company_profile,
            description,
            requirements,
            benefits,
            employment_type,
            required_experience,
            required_education,
            industry,
            function,
            telecommuting,
            has_company_logo,
            has_questions
        )

        warning_count = sum(
            1 for item in analysis
            if item["status"] == "Warning"
        )

        verification_count = sum(
            1 for item in analysis
            if item["status"] == "Needs verification"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Suspicious Indicators",
            warning_count
        )

        col2.metric(
            "Items to Verify",
            verification_count
        )

        for item in analysis:

            if item["status"] == "Warning":
                icon = "⚠️"

            elif item["status"] == "Needs verification":
                icon = "🔍"

            else:
                icon = "✅"

            with st.expander(
                f"{icon} {item['category']} — {item['status']}"
            ):

                st.write(
                    item["reason"]
                )

        # ==================================
        # 12. OVERALL ASSESSMENT
        # ==================================

        st.divider()

        st.subheader(
            "📋 Overall Assessment"
        )

        if warning_count > 0:

            st.warning(
                f"{warning_count} suspicious indicator(s) detected. "
                "Verify these details before trusting the job posting."
            )

        else:

            st.info(
                "No listed suspicious wording patterns were found. "
                "This does not prove that the job is genuine."
            )

        # ==================================
        # 13. JOB INFORMATION
        # ==================================

        st.divider()

        st.subheader(
            "📌 Job Information"
        )

        st.write(
            "**Job Title:**",
            title if title else "Not provided"
        )

        st.write(
            "**Company:**",
            company if company else "Not provided"
        )

        st.write(
            "**Industry:**",
            industry if industry else "Not provided"
        )

        st.write(
            "**Job Function:**",
            function if function else "Not provided"
        )

        # ==================================
        # 14. SAFETY RECOMMENDATIONS
        # ==================================

        st.divider()

        st.subheader(
            "🛡️ Safety Recommendations"
        )

        st.write(
            "1. Verify the company through its official website."
        )

        st.write(
            "2. Check the recruiter's identity and official email."
        )

        st.write(
            "3. Never pay money to obtain a job."
        )

        st.write(
            "4. Avoid sharing sensitive personal information with unverified recruiters."
        )

        st.write(
            "5. Verify salary, responsibilities and employment terms."
        )


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Based Fake Job Detection System | "
    "Hybrid Machine Learning + Rule-Based Analysis"
)
