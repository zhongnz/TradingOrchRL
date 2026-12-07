from concurrent.futures import ThreadPoolExecutor
from tradingorchrl.budget import Budget,BudgetExceeded
from tradingorchrl.channels import read

def test_concurrent_reservations(tmp_path):
    b=Budget(tmp_path/"budget.json",max_calls=4,limit_usd="1",input_cap=1000,output_cap=100,input_rate=".4",output_rate="1.6")
    def call(i):
        try:
            return b.reserve({"i":i})
        except BudgetExceeded:
            return None
    with ThreadPoolExecutor(max_workers=12) as pool:
        tickets=[x for x in pool.map(call,range(30)) if x is not None]
        assert sorted(tickets)==list(range(4))
        list(pool.map(lambda i:b.finish(i,dict(input_tokens=10,output_tokens=10)),tickets))
    assert b.summary()["attempts"]==4 and b.summary()["uncertain_attempts"]==0
    assert all(a["status"]=="reported" for a in read(tmp_path/"budget.json")["attempts"])
