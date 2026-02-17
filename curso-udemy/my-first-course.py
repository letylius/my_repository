if False:
    name = ['rafael', 'ana', 'paulo']
    mark = [8,9] 
    print(name[2])
    print(sum(mark)/len(mark))
    name2=('rafael','ana','paulo')
    name[0] = 'maria'
    # name2[0] = 'maria'  # This line is commented out because tuples are immutable
    print(name)
    print(name2)
    student = {'name' : ['rafael', 'ana', 'paulo'],
               'mark' : [8,9] }
    print(student['name'][0])

    x=10
    if x<11:
        print('x is less than 11')
    else: 
        print('x is greater than or equal to 11')   
    #diferente estructura
    print('x is less than 11' if x<11 else 'x is greater than or equal to 11')

    import numpy as np
    a = np.array([10,23,31])
    b = np.array([1,2,3])
    print(a[b>2])
    print(a[b%2==0])
    print(min(b))
    print(np.max(b))
    print(np.mean(b))

    import pandas as pd
    df = pd.DataFrame({'name' : ['rafael', 'ana','rafael', 'paulo'],
                         'mark' : [8,9,10,5] })
    df.groupby('name').mean()
    df.mark[df.name=='ana']
    df.mark[df.name=='rafael'].mean()

    import pandas as pd
    dataMarks = pd.read_excel('data.xlsx', sheet_name='marks')
    dataPeople = pd.read_excel('data.xlsx', sheet_name='people')
    dataAll = dataMarks.set_index('name').join(dataPeople.set_index('name'))
    marks = dataAll.groupby('name').mark.mean()

    print(marks)

import matplotlib.pyplot as plt
name =['a','b','c']
salaries =[100,200,300]
plt.plot(name,salaries)
plt.show() 