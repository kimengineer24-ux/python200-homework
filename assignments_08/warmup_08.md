# Week 8 Warmup

## Part 1: Cloud Concepts

### Question 1 Cloud computing allows you to pay for resources as you use them instead of purchasing and maintaining your own servers. This reduces upfront costs and allows you to adjust resources based on your needs.

### Question 2

Vertical scaling means upgrading an existing machine, such as adding more RAM or a faster GPU. Horizontal scaling means adding more machines to handle the workload.

- Viral web application: Horizontal scaling because more servers can handle the increased traffic.
- Model training: Vertical scaling because the machine needs a faster GPU and more RAM.
- Data pipeline: Horizontal scaling because the workload can be divided across multiple machines.# 
### Question 3

- Gmail: SaaS because it provides a ready-to-use email application.
- Azure Virtual Machines: IaaS because it provides virtual computing resources.
- AWS S3: IaaS because it provides cloud storage.
- GitHub Codespaces: PaaS because it provides a managed development environment.
- Snowflake: SaaS because it provides a managed data analytics platform.
- Supabase: BaaS because it provides backend services such as databases and authentication.

IaaS provides infrastructure. With Azure Virtual Machines, developers manage the operating system, applications, and data.

PaaS provides a managed development platform. With GitHub Codespaces, developers manage their code and development configuration.

SaaS provides ready-to-use software. With Gmail, users manage their account, settings, and content.

### Question 4

A managed data platform handles much of the infrastructure and maintenance for you. It saves time and simplifies data processing, but gives you less control over the underlying infrastructure.
### Question 5

Cloud computing may not be the best choice when a workload is constant and predictable, and owning dedicated hardware would be more cost-effective.

## Part 2: Cloud Landscape

### Question 1

- AWS: Offers a wide range of cloud services for businesses of all sizes.
- Google Cloud (GCP): Strong in data analytics, artificial intelligence, and machine learning.
- Microsoft Azure: Well suited for organizations already using Microsoft products and enterprise systems.
### Question 2

- Supabase offers a free tier for students.
- Students can create and manage their own projects.
- Supabase uses PostgreSQL, which supports the data engineering skills taught in this course.

When choosing a cloud provider, I should consider cost, accessibility, ease of use, and project requirements.

### Question 3

- Image storage: Object storage using Amazon S3.
- ML training: GPU compute using Amazon EC2.
- Web API: Serverless compute using Google Cloud Run.
- Language model response: LLM API using OpenAI.
### Question 4

I would create a weather analysis application that uses Supabase to store weather data and OpenAI to generate weather summaries.

Using one provider could simplify billing and management, but using multiple providers allows me to choose the best tools for each task.