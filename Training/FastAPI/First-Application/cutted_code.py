## Video 1
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
app = FastAPI()
posts: list[dict] = [
{
    "id" : 1,
    "title" : "FastAPI is awesome",
    "content" : "Python is great"
},
{
    "id" : 2,
    "title" : "FastAPI is not cool",
    "content": "Python is not great"
}
]
@app.get("/", response_class = HTMLResponse, include_in_schema = False)
@app.get("/posts", response_class = HTMLResponse, include_in_schema = False)
def home():
    return f"<h1> {posts[0]['title']} </h1> <p> {posts[0]['content']} </p>"
@app.get("/api/posts")
def get_posts():
    return posts

## Video 2
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
app = FastAPI()
templates = Jinja2Templates(directory = "templates")
posts: list[dict] = [
{
    "id" : 1,
    "title" : "FastAPI is awesome",
    "content" : "Python is great"
},
{
    "id" : 2,
    "title" : "FastAPI is not cool",
    "content": "Python is not great"
}
]
@app.get("/", include_in_schema = False)
@app.get("/posts", include_in_schema = False)
def home(request:Request):
    return templates.TemplateResponse(request, "home.html",context = {"posts":posts, "title":"Home"}) ## Context are the variables passed to the jinga 
@app.get("/api/posts")
def get_posts():
    return posts

@app.get("/api/posts/{post_id}")
def get_post(post_id:int):
    for post in posts:
        if post["id"] ==post_id:
            return post
        return{"error":"Post not found"}

### Video 3
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException
app = FastAPI()
templates = Jinja2Templates(directory = "templates")
posts: list[dict] = [
{
    "id" : 1,
    "title" : "FastAPI is awesome",
    "content" : "Python is great"
},
{
    "id" : 2,
    "title" : "FastAPI is not cool",
    "content": "Python is not great"
}
]
@app.get("/", include_in_schema = False, name = "home")
@app.get("/posts", include_in_schema = False, name = "posts")
@app.get("/posts/{post_id}", include_in_schema = False, name = "get_post")
def home(request:Request, post_id:int = None):
    if post_id is not None:
        for post in posts:
            if post["id"] == post_id:
                return templates.TemplateResponse(request, "post.html", context = {"post": post, "title": post["title"]})
        raise HTTPException(status_code = status.HTTP_404_NOT_FOUND, detail = f"Post with id {post_id} not found")
    return templates.TemplateResponse(request, "home.html",context = {"posts":posts, "title":"Home"}) ## Context are the variables passed to the jinga 
@app.get("/api/posts")
def get_posts():
    return posts

@app.get("/api/posts/{post_id}")
def get_post(post_id:int):
    for post in posts:
        if post["id"] == post_id:
            return post
    raise HTTPException(status_code = status.HTTP_404_NOT_FOUND, detail = f"Post with id {post_id} not found")

@app.exception_handler(StarletteHTTPException)
def general_http_exception_handler(request:Request, exception: StarletteHTTPException):
    message = (
        exception.detail if exception.detail else "An error occurred"
    )
    if request.url.path.startswith("/api"):
        return JSONResponse(
            status_code = exception.status_code,
            content  = {"detail": message}
        )
    return templates.TemplateResponse(request, "error.html", context = {"status_code": exception.status_code, "error_message":message}, status_code = exception.status_code)

@app.exception_handler(RequestValidationError)

def validation_exception_handler(request:Request, exception: RequestValidationError):
    if request.url.path.startswith("/api"):
        return JSONResponse(
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY,
            content = {"detail": exception.errors()}
        )
    return templates.TemplateResponse(
        request, 
        "error.html",
          context = {"status_code": status.HTTP_422_UNPROCESSABLE_ENTITY,'error_message':'Invalid Request, please check your input and try again'}, status_code = status.HTTP_422_UNPROCESSABLE_ENTITY)
