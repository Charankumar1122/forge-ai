# ForgeAI – Intelligent HR Policy Assistant

### An AI-powered assistant for retrieving accurate answers from HR policy documents using Retrieval-Augmented Generation (RAG).

## Project Overview

ForgeAI is an intelligent HR Policy Assistant developed to help employees quickly access and understand company HR policies through natural-language questions.

Instead of manually searching through lengthy policy documents, employees can ask questions in simple English and receive relevant answers based on the information available in the company's official policy documents.

The system combines **Retrieval-Augmented Generation (RAG), a locally running Large Language Model (LLM), and deterministic answer verification** to improve answer reliability and reduce unsupported responses.

The application is developed using Python and Streamlit, with local LLM inference powered by llama.cpp.

---

## Problem Statement

Employees often need to refer to multiple HR policy documents to understand company rules and procedures.

Manually searching through these documents can be time-consuming and may lead to misunderstandings, particularly when policies contain specific conditions, eligibility requirements, exceptions, and numerical limits.

General-purpose AI chatbots may also generate answers that sound convincing but are not actually supported by company policies.

**ForgeAI addresses these challenges by providing a document-grounded HR assistant that retrieves relevant policy information and checks generated answers against available evidence.**

---

## Key Features

- **Natural Language Querying:** Employees can ask HR-related questions using everyday language.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from the uploaded HR policy documents.
- **Local LLM Inference:** Uses a locally hosted Qwen 2.5 model through llama.cpp.
- **Evidence-Based Verification:** Uses deterministic verification logic to assess whether generated answers are supported by retrieved evidence.
- **Safe Refusal Mechanism:** Avoids presenting unsupported information as established company policy.
- **Source-Aware Responses:** Connects answers to the relevant policy evidence.
- **Multiple Policy Support:** Works with different HR policy documents.
- **Streamlit Interface:** Provides a simple and interactive web interface.

---

## System Architecture

The application follows a Retrieval-Augmented Generation workflow.

```text
              EMPLOYEE
                  |
                  v
          Enter HR Question
                  |
                  v
          STREAMLIT INTERFACE
                  |
                  v
          QUERY PROCESSING
                  |
                  v
          DOCUMENT RETRIEVAL
                  |
          +-------+--------+
          |                |
          v                v
      Leave Policy    Travel & Expense
                         Policy
          |                |
          +-------+--------+
                  |
                  v
          RELEVANT EVIDENCE
                  |
                  v
          LOCAL LLM (QWEN 2.5)
                  |
                  v
          GENERATED ANSWER
                  |
                  v
        DETERMINISTIC VERIFIER
                  |
          +-------+--------+
          |                |
          v                v
     SUPPORTED         UNSUPPORTED
          |                |
          v                v
     VERIFIED        SAFE REFUSAL
      RESPONSE
```

### How It Works

1. **User Query:** The employee enters an HR-related question through the Streamlit interface.
2. **Query Processing:** The application processes the question to improve document retrieval.
3. **Document Retrieval:** Relevant passages are retrieved from the available HR policy documents.
4. **Answer Generation:** The local Qwen 2.5 language model generates an answer using the retrieved information.
5. **Answer Verification:** A deterministic verification component checks the generated answer against the retrieved evidence.
6. **Final Response:** The application returns a supported response or safely handles unsupported information.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web interface |
| Qwen 2.5 1.5B Instruct | Local language model |
| llama.cpp | Local LLM inference |
| GGUF | Quantized model format |
| RAG | Retrieval-Augmented Generation |
| Pytest | Automated testing |

---

## HR Policy Documents

The project currently works with the following policy documents:

1. **Leave Policy** – Information about employee leave entitlements and related conditions.
2. **Travel and Expense Policy** – Information about travel allowances, meal allowances, and expense-related rules.
3. **Working Hours and Overtime Policy** – Information about working schedules, overtime, and applicable allowances.

These documents form the knowledge base used to retrieve relevant information when employees submit questions.

---

## Example Queries

The following examples demonstrate the types of questions ForgeAI is designed to handle.

| Employee Question | Expected Behaviour |
|---|---|
| How many annual leave days do full-time shore staff receive? | Retrieve the applicable leave entitlement. |
| What is the international daily meal allowance? | Retrieve the applicable international travel allowance. |
| What is the Port operations night shift allowance? | Retrieve the relevant shift allowance and conditions. |
| What is the UK national average annual leave? | Avoid presenting unsupported information as company policy. |

The application is designed to distinguish between information supported by company documents and information that cannot be established from the available evidence.

---

## Installation and Setup

Follow these steps to run ForgeAI locally.

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd forgeai
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows:**

```powershell
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Local Model

Ensure that the required GGUF model is available in the project's `models` directory.

The project uses:

- Qwen 2.5 1.5B Instruct – Q4_K_M
- GGUF model format

The model file must be available at the path expected by the application.

**Note:** Large model files may need to be downloaded separately rather than committed directly to GitHub.

### 6. Run the Application

Start the Streamlit application using the project's main application file.

```bash
streamlit run app.py
```

Replace `app.py` with the actual Streamlit entry-point filename if it is different.

Once the application starts, open the local URL displayed in the terminal.

---

## Testing and Evaluation

ForgeAI includes automated tests and HR policy evaluation scenarios to assess answer correctness, evidence support, and safe refusal behaviour.

The reported evaluation results are:

| Evaluation Metric | Result |
|---|---:|
| Automated Tests | 39/39 Passed |
| HR Evaluation Cases | 16/16 Passed |
| Holdout Accuracy | 100% |
| Detected Hallucinations | 0 |
| Wrong Refusals | 0 |

**Note:** These results represent the reported outcomes on the project's evaluation datasets. They should not be interpreted as a guarantee of perfect accuracy for every possible user query.

To execute the automated tests:

```bash
pytest -v
```

---

## Project Structure

The following is an illustrative overview of the project organization. Actual filenames and directories may vary.

```text
forgeai/
│
├── models/
│   └── qwen2.5-1.5b-instruct-q4_k_m.gguf
│
├── policies/
│   ├── leave_policy.pdf
│   ├── travel_and_expense_policy.pdf
│   └── working_hours_and_overtime.pdf
│
├── forgeai/
│   ├── retrieval.py
│   ├── generator.py
│   ├── runtime.py
│   ├── verifier.py
│   └── prompts.py
│
├── tests/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Advantages

- Reduces the time required to search through HR policy documents.
- Provides a conversational way to access company policy information.
- Uses retrieved policy evidence to ground generated responses.
- Includes deterministic verification to help identify unsupported answers.
- Supports local model inference without depending on an external LLM API.
- Provides a foundation for expanding HR knowledge management systems.

---

## Future Enhancements

Potential improvements include:

- Cloud deployment for wider accessibility.
- Employee authentication and role-based access control.
- Support for multiple organizations and policy collections.
- Integration with existing HR management systems.
- Improved document management and policy update workflows.
- Expanded evaluation across additional HR scenarios.
- Performance optimization for larger language models and datasets.

---

## Conclusion

ForgeAI demonstrates how Retrieval-Augmented Generation and local Large Language Models can be combined to build a practical HR Policy Assistant.

By retrieving information from company policy documents and applying deterministic verification before returning answers, the system aims to make HR information more accessible while reducing unsupported AI-generated responses.

The project provides a foundation for developing more reliable, evidence-based AI assistants for organizational knowledge management.

---

**Project:** ForgeAI – Intelligent HR Policy Assistant  
**Domain:** Artificial Intelligence | Natural Language Processing | HR Technology  
**Primary Technologies:** Python, Streamlit, RAG, Qwen 2.5, llama.cpp
