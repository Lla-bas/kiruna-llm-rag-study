# Traccia ufficiale del progetto — LLM for Software Engineering (a.y. 2026-2027)

Fonte: file aperto nell'IDE `regole,rif,taskA.md` (a.y. 2026-2027).
Questo file è una copia integrale della traccia ufficiale; nulla è stato inventato.

## Project Assignment

- Teams of 5 people
- Select 3 project proposals (at least one T, one A) that you would like to do
- We will assign you – if possible – one of the projects that you have selected
- To define your team, fill the following Google Form
  - https://forms.gle/LPuVi5g413kpXDft7
- If you do not reach a team of 5 people, fill the following Google Form. A team will be formed by the instructors. Please note that the teams built in this way are not negotiable.
  - https://forms.gle/e1KrcYsDXCJ9eJSF8


## Project Evaluation

- Deadline for project hand-in: before the beginning of next academic year (September, 2026)
- Deadlines to have the LLM exam registered in a specific session
  - Winter session -> January 31, 2027
  - Summer session -> June 30, 2027
  - Autumn session -> September 15, 2027
- Project points: 15/30 points
- You will have to discuss the project (20 minutes presentation over slides, in presence, including Q&A)
- Project is not optional. Failure to pass the written exam within the academic year will require participating to another project team in next academic year.


## Project Delivery

- Project template: https://dbdmg.polito.it/dbdmg_web/wp- content/uploads/2025/12/Project-template.zip
- To deliver the project, you have to submit (via mail to the instructors):
  - The link to a GitHub project with your replication package
  - The document describing your project work: a technical report created using Overleaf. The document must be contained in the GitHub project, under the /report folder. Max length: 6 pages (excluding references, appendices, and tables with data if needed)


## Project Categories

- T (SemEval Tasks): technical projects in which you will apply LLM models to solve SemEval challenges.
  - Responsible: prof. Flavio Giobergia
  - Task descriptions: https://dbdmg.polito.it/dbdmg_web/wp- content/uploads/2026/11/Project_Proposal_2627_LLM4se.pdf
- A (Application): projects in which you will analyze the effectiveness of the application of LLMs in various Software Engineering tasks.
  - Responsible: prof. Riccardo Coppola


## Project Tutorship

- You can schedule two 30-minute slots per team for project tutorship
- T (SemEval Tasks): send an e-mail to:
  - claudio.savelli@polito.it (tasks 2, 3, 5, 7, 8, 12)
  - lorenzo.vaiani@polito.it (tasks 1, 4, 6, 9, 10, 11)
- A (Application Tasks): send an e-mail to:
  - anna.arnaudo@polito.it (A1, A2, A3, A4)
  - martina.ullasci@polito.it (A5)

## A3: Investigating the Impact of Data Curation on LLMs: The Kiruna Case Study

- Kiruna, Sweden, is undergoing a major urban relocation due to ground subsidence caused by mining activities. This transformation involves complex decisions concerning urban planning, infrastructure, cultural heritage, and local communities.
- LLMs supported by Retrieval-Augmented Generation (RAG) can help interpret these transformations. However, the composition of the underlying document collections may influence the information and perspectives presented to users.

### Research Questions

- How does the composition of archival collections affect the accuracy and completeness of LLM-generated answers about Kiruna?
- Do technical and socio-cultural document collections lead to different perspectives on Kiruna's urban transformation?
- How do RAG-based answers compare with those generated without external documents?

### Minimum Requirements

- Dataset: Collect at least 30–50 publicly available documents about Kiruna's urban transformation. Organise them into 2 collections: technical/institutional sources (e.g., urban plans, mining reports, regulations) and historical/socio-cultural sources (e.g., heritage records, local history, community narratives). Prepare at least 20 evaluation questions covering both perspectives.
- System Implementation: Include:
  - One baseline LLM answering questions without external documents.
  - One basic RAG pipeline using an existing framework (e.g., LangChain or LlamaIndex).
  - Two RAG configurations using the different document collections, with the same model and retrieval settings.
- Evaluation: Use at least two of the following methods:
  - Factual accuracy and completeness against reference information.
  - Faithfulness to retrieved documents and identification of unsupported claims.
  - Comparison of perspectives, topics, and information emphasised across configurations.
  - Comparison of RAG and non-RAG responses.

