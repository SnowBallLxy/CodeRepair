from repairer.data.err_example import ErrExample, CodeLine, ErrLine
from typing import List
struct_err=[
    "at end of input",
    "expected ‘}’",
    "expected ‘{’"
]
stmt_err=[

]
data_err=[

]

def is_struct_err(err_lines : List[ErrLine]):
    for err in err_lines:
        for i in struct_err:
            if str.find(str.join(err.msg),i)!=-1:
                return True
    return False

def cut_code(ex : ErrExample):
    if is_struct_err(ex.err_lines):
        print(ex.err_lines[0])
        return 1
    else:
        return 0