from dotenv import load_dotenv

from graph.graph import app


load_dotenv()

def main():
    pass
    

if __name__ == "__main__":
    # res = app.invoke(input={"question": "Should a mid-sized e-commerce company with around 200 employees and 500,000 monthly active users migrate from a monolithic architecture to microservices"})
    res = app.invoke(input={"question": "Should a mid-sized e-commerce company with around 200 employees and 500,000 monthly active users migrate from a monolithic architecture to microservices. Just give me a basic overview without going deep into very much detail."})
    print(res["response"])
