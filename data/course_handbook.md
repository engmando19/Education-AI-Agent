# AI Agents Lab - Course Handbook (2026/2027)

## Course identity

AI Agents Lab is a fourth-year, one-semester course. Course code CS-441.
The instructor is Dr. Hana Farouk. Teaching assistant for the lab sessions is
Eng. Omar Adel. The course runs for fourteen weeks and meets twice a week: one
90-minute lecture on Sunday and one 3-hour lab on Tuesday.

The lab room is B-214 in the engineering building. Lab machines are shared and
are reserved for the Tuesday session only; students are expected to bring a
laptop for their own work.

## Learning outcomes

By the end of the course a student should be able to: build a retrieval-augmented
generation pipeline, choose and justify an embedding model and a vector store,
orchestrate an agent with LangChain, evaluate an agent's answers for grounding,
and explain the trade-offs between local inference and external APIs.

## Grading

The final grade is built from four components:

| Component | Weight | Notes |
| --- | --- | --- |
| Lab assignments (6 of them) | 20% | Dropped lowest one |
| Midterm written exam | 20% | Week 7 |
| Course project | 45% | Submitted week 13, demonstrated live |
| Final oral demo | 15% | Week 14, 10 minutes per student |

The project is graded on four criteria, each worth an equal share of the 45%:
working software, code quality, the written README, and the student's ability to
explain their own architecture. A project that runs but cannot be explained
loses the explanation quarter.

## Deadlines and late policy

The project is due on Thursday of week 13 at 23:59. Late submissions lose 5
points per calendar day from the project mark, up to a maximum of 20 points.
After four days the project is not accepted and the student must sit a
replacement oral exam.

Extenuating circumstances (illness, family emergency) must be reported to the
course instructor before the deadline, not after it. A medical certificate is
required within five working days.

## Tools and external services

Students may use any open-source library. Paid API keys are not required for any
assignment and no student is expected to buy credits. Local inference through
Ollama is the supported default, because the lab network blocks outbound calls
to most commercial model providers.

If a student wants to demonstrate an external API, they must also show the same
project working with a local model, and they must keep the API key in an
environment variable rather than in the source code. A key committed to a public
repository is treated as a security incident and reported to the department.

## Plagiarism and collaboration

Discussion between students is encouraged. Copying code is not. Any library or
generated code that the student did not write must be identified in the README
with its source. A project is considered the student's own work if the student
can modify it live during the demo.

## Office hours

Dr. Farouk holds office hours on Monday 11:00 to 13:00 in room C-105. Eng. Adel
answers questions on the course channel during lab days between 14:00 and 17:00.
Questions sent after 20:00 are answered the next working day.

## Hardware guidance

A laptop with 8 GB of RAM can run the whole course project if the model is kept
small. The department does not provide GPUs for this course. Students who need
more compute may use the shared GPU node, but only through the reservation
system, and only for the final demo week.
