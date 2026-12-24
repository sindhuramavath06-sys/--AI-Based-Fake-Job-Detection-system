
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


def job_detection_page():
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

            # Save this checked posting for the new session-based duplicate checker
            if "job_history" not in st.session_state:
                st.session_state.job_history = []
            st.session_state.job_history.append({
                "title": title,
                "company": company,
                "text": job_text,
                "prediction": "Potentially Fake" if prediction == 1 else "Potentially Genuine",
                "fake_probability": float(fake_probability)
            })
            st.session_state.latest_report = {
                "title": title,
                "company": company,
                "prediction": "Potentially Fake" if prediction == 1 else "Potentially Genuine",
                "fake_probability": float(fake_probability),
                "analysis": analysis,
                "warning_count": sum(1 for item in analysis if item["status"] == "Warning"),
                "verification_count": sum(1 for item in analysis if item["status"] == "Needs verification")
            }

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
# 16. NEW FEATURE: SCREENSHOT SCANNER (OCR)
# ==========================================

def screenshot_scanner_page():
    st.title("🖼️ Screenshot Job Scanner")
    st.write("Upload a screenshot of a job advertisement to extract its text.")
    uploaded_image = st.file_uploader(
        "Upload job screenshot",
        type=["png", "jpg", "jpeg"],
        key="job_screenshot"
    )

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded job screenshot", use_container_width=True)
        if st.button("Extract Text from Screenshot", type="primary"):
            try:
                from PIL import Image
                import pytesseract
                image = Image.open(uploaded_image)
                extracted_text = pytesseract.image_to_string(image).strip()
                if extracted_text:
                    st.session_state.ocr_text = extracted_text
                    st.success("Text extracted successfully.")
                else:
                    st.warning("No readable text was found. Try a clearer screenshot.")
            except ImportError:
                st.error("OCR packages are missing. Run: pip install pillow pytesseract")
            except Exception as exc:
                st.error("OCR could not run. Install the Tesseract OCR application and try again.")
                st.caption(str(exc))

    if st.session_state.get("ocr_text"):
        st.subheader("Extracted Job Text")
        st.text_area(
            "Review and edit the extracted text",
            value=st.session_state.ocr_text,
            height=220,
            key="ocr_text_editor"
        )
        if st.button("Save edited text for Job Detection"):
            st.session_state.ocr_text = st.session_state.ocr_text_editor
            st.success("Text saved. Open Job Detection and choose 'Paste Job Description'.")


# ==========================================
# 17. NEW FEATURE: DUPLICATE JOB DETECTION
# ==========================================

def duplicate_job_page():
    st.title("🧾 Duplicate Job Detection")
    st.write(
        "Compare a new posting with jobs checked earlier in this same browser session. "
        "This does not search the entire internet or external job portals."
    )
    new_job = st.text_area("Paste a job posting to compare", height=180)
    history = st.session_state.get("job_history", [])

    if st.button("Check for Similar Jobs", type="primary"):
        if not new_job.strip():
            st.warning("Paste a job posting first.")
        elif not history:
            st.info("No earlier jobs have been checked in this session. Check a job first.")
        else:
            from difflib import SequenceMatcher
            new_clean = clean_text(new_job)
            comparisons = []
            for old in history:
                old_clean = clean_text(old.get("text", ""))
                similarity = SequenceMatcher(None, new_clean, old_clean).ratio()
                comparisons.append((similarity, old))
            comparisons.sort(key=lambda item: item[0], reverse=True)
            best_score, best_job = comparisons[0]
            st.metric("Highest similarity", f"{best_score * 100:.1f}%")
            if best_score >= 0.80:
                st.warning("This posting is highly similar to a job checked earlier in this session.")
            elif best_score >= 0.55:
                st.info("Some similarities were found. Review the details manually.")
            else:
                st.success("No strong text similarity was found in this session's history.")
            st.write("**Closest earlier posting:**", best_job.get("title") or "Untitled")
            st.write("**Company:**", best_job.get("company") or "Not provided")
            st.caption("Similarity is a text comparison score, not proof that two postings are fraudulent or identical.")


# ==========================================
# 18. NEW FEATURE: COMPANY WEBSITE CHECK
# ==========================================

def company_verification_page():
    st.title("🌐 Company Website & Email Check")
    st.write(
        "This tool checks basic website availability and whether an email domain "
        "matches the website domain. It cannot certify that a company or job is genuine."
    )
    website = st.text_input("Company website URL (example: https://example.com)")
    recruiter_email = st.text_input("Recruiter email (optional)")

    if st.button("Check Company Details", type="primary"):
        from urllib.parse import urlparse
        import urllib.request

        if not website.strip():
            st.warning("Enter a company website URL.")
        else:
            url = website.strip()
            if not urlparse(url).scheme:
                url = "https://" + url
            parsed = urlparse(url)
            if not parsed.hostname or "." not in parsed.hostname:
                st.error("Please enter a valid website address.")
            else:
                domain = parsed.hostname.lower().removeprefix("www.")
                try:
                    request = urllib.request.Request(
                        url,
                        headers={"User-Agent": "Mozilla/5.0"},
                        method="HEAD"
                    )
                    with urllib.request.urlopen(request, timeout=6) as response:
                        st.success(f"Website responded. HTTP status: {response.status}")
                except Exception:
                    st.warning(
                        "The website could not be reached with this basic check. "
                        "It may be temporarily unavailable or block automated requests."
                    )

                if recruiter_email.strip():
                    email_domain = recruiter_email.strip().rsplit("@", 1)[-1].lower()
                    if "@" not in recruiter_email or not email_domain:
                        st.warning("The recruiter email format does not look valid.")
                    elif email_domain.removeprefix("www.") == domain:
                        st.success("Recruiter email domain matches the website domain.")
                    else:
                        st.warning(
                            f"Email domain ({email_domain}) differs from website domain ({domain}). "
                            "Verify the recruiter through an official company contact."
                        )
                st.info(
                    "A working website or matching email domain does not prove legitimacy. "
                    "Scammers can create websites and look-alike email addresses."
                )


# ==========================================
# 19. NEW FEATURE: JOB-SAFETY CHATBOT
# ==========================================

def safety_chatbot_page():
    st.title("💬 Job Safety Assistant")
    st.write("Ask general questions about checking job offers and avoiding recruitment scams.")
    question = st.text_input("Your question", key="safety_question")
    if st.button("Ask Assistant"):
        q = question.lower()
        if any(word in q for word in ["fee", "payment", "money", "deposit", "registration"]):
            answer = "Be cautious if an employer asks you to pay to apply, get selected, receive an offer letter, or attend mandatory training. Verify independently before taking action."
        elif any(word in q for word in ["email", "gmail", "recruiter", " hr "]):
            answer = "Check whether the recruiter uses an official company domain. Contact the company using contact details published on its official website, not only details in the message."
        elif any(word in q for word in ["website", "company", "verify", "genuine", "real"]):
            answer = "Look for a consistent company name, official website, real contact details, a matching job listing on the careers page, and an independently verifiable recruiter."
        elif any(word in q for word in ["salary", "too high", "income", "easy money"]):
            answer = "Compare the salary with similar roles and check whether the responsibilities and required skills are clearly explained. Unusually high pay for vague work deserves extra verification."
        elif any(word in q for word in ["personal", "documents", "bank", "otp", "password"]):
            answer = "Do not share passwords, OTPs, banking credentials, or sensitive identity documents with an unverified recruiter. Use official and secure company channels."
        elif any(word in q for word in ["interview", "selection", "offer letter"]):
            answer = "Check the interview process and verify the offer directly with the company's official HR contact. Be careful with guaranteed selection claims."
        else:
            answer = "Check the company independently, verify the recruiter, read the job responsibilities carefully, and never pay money to obtain a job. The app's prediction is only an estimate."
        st.info(answer)
    st.caption("This is a rule-based safety helper, not a human recruiter or legal service.")


# ==========================================
# 20. NEW FEATURE: PDF ANALYSIS REPORT
# ==========================================

def pdf_report_page():
    st.title("📄 Download Job Analysis Report")
    report = st.session_state.get("latest_report")
    if not report:
        st.info("First analyze a job in the Job Detection page. Then return here to download its report.")
        return

    st.write("**Job title:**", report.get("title") or "Not provided")
    st.write("**Company:**", report.get("company") or "Not provided")
    st.write("**Result:**", report["prediction"])
    st.write("**Estimated fake probability:**", f'{report["fake_probability"] * 100:.2f}%')

    try:
        from io import BytesIO
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas

        buffer = BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        page_width, page_height = A4
        y = page_height - 55

        def write_line(value, font="Helvetica", size=10, gap=17):
            nonlocal y
            pdf.setFont(font, size)
            # Wrap long text so it remains inside the page.
            words = str(value).split()
            line = ""
            for word in words:
                candidate = (line + " " + word).strip()
                if pdf.stringWidth(candidate, font, size) > page_width - 100:
                    pdf.drawString(50, y, line)
                    y -= gap
                    line = word
                else:
                    line = candidate
            if line:
                pdf.drawString(50, y, line)
                y -= gap
            if y < 65:
                pdf.showPage()
                y = page_height - 55

        write_line("AI-BASED FAKE JOB DETECTION REPORT", "Helvetica-Bold", 15, 25)
        write_line("Job title: " + (report.get("title") or "Not provided"))
        write_line("Company: " + (report.get("company") or "Not provided"))
        write_line("Result: " + report["prediction"])
        write_line("Estimated fake probability: " + f'{report["fake_probability"] * 100:.2f}%')
        write_line("Suspicious indicators: " + str(report["warning_count"]))
        write_line("Items needing verification: " + str(report["verification_count"]))
        y -= 8
        write_line("CATEGORY-WISE ANALYSIS", "Helvetica-Bold", 12, 20)
        for item in report.get("analysis", []):
            write_line(f'{item["category"]} — {item["status"]}', "Helvetica-Bold", 10)
            write_line(item["reason"], "Helvetica", 9, 14)
        y -= 5
        write_line("Important: This AI result is an estimate, not proof of fraud or authenticity.")
        pdf.save()
        buffer.seek(0)

        st.download_button(
            "⬇️ Download PDF Report",
            data=buffer.getvalue(),
            file_name="fake_job_analysis_report.pdf",
            mime="application/pdf"
        )
    except ImportError:
        st.error("PDF package is missing. Run: pip install reportlab")


# ==========================================
# 21. APP NAVIGATION
# ==========================================

st.sidebar.title("Project Menu")
selected_page = st.sidebar.radio(
    "Choose a feature",
    [
        "Job Detection",
        "Screenshot Scanner",
        "Duplicate Job Detection",
        "Company Verification",
        "AI Safety Chatbot",
        "PDF Analysis Report"
    ]
)

if selected_page == "Job Detection":
    job_detection_page()
elif selected_page == "Screenshot Scanner":
    screenshot_scanner_page()
elif selected_page == "Duplicate Job Detection":
    duplicate_job_page()
elif selected_page == "Company Verification":
    company_verification_page()
elif selected_page == "AI Safety Chatbot":
    safety_chatbot_page()
elif selected_page == "PDF Analysis Report":
    pdf_report_page()


# ==========================================
# 22. FOOTER
# ==========================================

st.divider()
st.caption(
    "AI-Based Fake Job Detection System | "
    "Hybrid Machine Learning + Rule-Based Analysis"
)



