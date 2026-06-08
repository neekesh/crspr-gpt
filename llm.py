from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.schema import AIMessage, HumanMessage, SystemMessage
import requests
import json
from crisprgpt.safety import (
    WARNING_PRIVACY,
    check_stopping_keywords,
    contains_identifiable_genes,
)
from util import get_logger
import dotenv
import os

dotenv.load_dotenv()
logger = get_logger(__name__)

QA_SYSTEM_PROMPT = """You are an expert in CRISPR gene-editing and molecular biology.
Answer questions clearly and accurately for researchers.
If you are unsure, say so. Do not provide instructions for harmful or unethical applications.
Keep answers concise but thorough."""

OPENAI_KEY_MISSING = (
    "OpenAI API key not configured. "
    "Set OPENAI_KEY in the .env file next to the application."
)


class FakeChatOpenAI:  ## For debug purpose only
    def __init__(self, **kwargs):
        pass

    def __call__(self, inputs):
        logger.info("FakeChatOpenAI Called")
        response = input()
        return AIMessage(content=response)

class IdentifiableGeneError(ValueError): pass

class OpenAIChat:
    openai_key = os.getenv("OPENAI_KEY")
    deepseek_key = os.getenv("DEEPSEEK_API_KEY")
    qa_model_name = os.getenv("QA_MODEL", "deepseek-chat")
    _openai_models = None

    @classmethod
    def _ensure_openai_models(cls):
        if cls._openai_models is not None:
            return cls._openai_models
        if not cls.openai_key:
            raise IdentifiableGeneError(OPENAI_KEY_MISSING)

        model4_turbo = ChatOpenAI(
            openai_api_key=cls.openai_key, model_name="gpt-4-turbo"
        )
        model4 = ChatOpenAI(openai_api_key=cls.openai_key, model_name="gpt-4o")
        model3 = ChatOpenAI(openai_api_key=cls.openai_key, model_name="gpt-4o")
        cls._openai_models = {
            "model4_turbo": model4_turbo,
            "model4": model4,
            "model3": model3,
            "model4_turbo_json": model4_turbo.bind(
                response_format={"type": "json_object"}
            ),
            "model4_json": model4.bind(response_format={"type": "json_object"}),
        }
        return cls._openai_models

    @classmethod
    def chat(cls, request, use_GPT4=True, use_GPT4_turbo=False):
        if contains_identifiable_genes(request):
            raise IdentifiableGeneError(WARNING_PRIVACY)
        models = cls._ensure_openai_models()
        if use_GPT4_turbo:
            response = models["model4_turbo_json"].invoke(request).content
        elif use_GPT4:
            response = models["model4_json"].invoke(request).content
        else:
            response = models["model3"]([HumanMessage(content=request)]).content
        logger.info(response)

        ## postprocessing
        response = response.lstrip("```json")
        response = response.lstrip("```")
        response = response.rstrip("```")
        response = response.strip()

        json_response = json.loads(response)
        return json_response

    @classmethod
    def _get_deepseek_qa(cls):
        if not cls.deepseek_key:
            return None
        return ChatOpenAI(
            openai_api_key=cls.deepseek_key,
            openai_api_base="https://api.deepseek.com",
            model_name=cls.qa_model_name,
            temperature=0.3,
        )

    @classmethod
    def QA(cls, request, use_GPT4=False):
        if contains_identifiable_genes(request):
            raise IdentifiableGeneError(WARNING_PRIVACY)

        stopping_result = check_stopping_keywords(request)
        if stopping_result != "ok":
            return stopping_result

        question = request.removeprefix("Q:").strip()
        if not question:
            return 'Please enter a question after "Q:". For example, "Q: What is CRISPR?"'

        deepseek_qa = cls._get_deepseek_qa()
        if deepseek_qa is None:
            return (
                "DeepSeek API key not configured. "
                "Set DEEPSEEK_API_KEY in your .env file to use QA mode."
            )

        messages = [
            SystemMessage(content=QA_SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
        try:
            response = deepseek_qa.invoke(messages).content
            logger.info(response)
            return response
        except Exception as ex:
            logger.error(f"DeepSeek QA error: {ex}")
            return f"Error getting answer from DeepSeek: {ex}"
