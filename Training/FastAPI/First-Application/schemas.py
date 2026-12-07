from pydantic import BaseModel, ConfigDict, Field
class PostModel(BaseModel):
    title: str = Field(min_length = 1, max_length = 100)
    content: str = Field(min_length = 1)
    author: str = Field(min_length = 1)

class PostCreate(PostModel):
    pass

class PostResponse(PostModel): # Defines what we return from the api
    model_config = ConfigDict(from_attributes =True) ## Can read data from objects not just dictionaries so it can read from databases
    id:int
    date_posted:str