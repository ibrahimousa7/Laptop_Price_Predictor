import pandas as pd


df = pd.read_csv('C:\Ibrahim Mousa\collage\GDG\Sesone 2\Project\Dataset\laptop_data.csv')

df.drop(columns=['Unnamed: 0'], inplace=True)

df['Ram'] = df['Ram'].map(lambda x : int(x.replace('GB','')))       
df['Weight'] = df['Weight'].str.replace('kg','').astype('float32') 
 
df[~df['Memory'].str.contains('SSD|HDD|Flash Storage')]

def memory_feature(memory):
    memory = memory.strip()
    
    if '+' in memory:
        memory_type = 'Hybrid'
        memory_size = 0
        parts = memory.split(' + ')
        for i in range(2):
            if 'GB' in parts[i]:
                memory_size += float(parts[i].split('GB ')[0])
            
            elif 'TB' in parts[i]:
                memory_size += float(parts[i].split('TB ')[0]) * 1024
        
    elif 'GB' in memory:
        memory_size, memory_type = memory.split('GB ')
        memory_size = float(memory_size)

    elif 'TB' in memory:
        memory_size, memory_type = memory.split('TB ')
        memory_size = float(memory_size)
        memory_size = memory_size * 1024
        
    return pd.Series([memory_size, memory_type])

df[['MemorySizeGB', 'MemoryType']] = df['Memory'].apply(memory_feature)

df.drop('Memory', axis=1, inplace=True)

df = df.loc[df['OpSys'] != 'Android']


def OpSys_Feature(OS):
    if OS == 'Windows 10' or OS == 'Windows 7' or OS == 'Windows 10 S':
        return 'Windows'
    elif OS == 'macOS' or OS == 'Mac OS X':
        return 'Mac'
    elif OS == 'Linux':
        return 'Linux'
    elif OS == 'Chrome OS':
        return 'Chrome OS'
    else:
        return 'No OS'
    
df['OS'] = df['OpSys'].apply(OpSys_Feature)
df.drop(columns = ['OpSys'], inplace=True)

df['Touchscreen'] = df['ScreenResolution'].apply(lambda x:1 if 'Touchscreen' in x else 0)
df['IPS'] = df['ScreenResolution'].apply(lambda x:1 if 'IPS' in x else 0)
df['FullHD'] = df['ScreenResolution'].apply(lambda x:1 if 'Full HD' in x else 0)
df.drop(columns='ScreenResolution', inplace=True)


df['Cpu'] = df['Cpu'].apply(lambda x:" ".join(x.split()[0:3]))

df = df.loc[df['Cpu'] != 'Samsung Cortex A72&A53']
def CpuName_feature(CPU):
    if CPU == 'Intel Core i7' or CPU == 'Intel Core i5' or CPU == 'Intel Core i3':
        return CPU
    elif 'Intel' in CPU:
        return 'Other Intel CPU'
    else:
        return 'AMD'

df['CpuBrand'] = df['Cpu'].apply(CpuName_feature)
df.drop('Cpu', axis=1, inplace=True)


df['Gpu'] = df['Gpu'].apply(lambda x:" ".join(x.split()[0:3]))
def Gpu_feature(GPU):
    if 'Intel' in GPU:
        return 'Intel'
    elif 'AMD' in GPU:
        return 'AMD'
    else:
        return 'Nvidia'
    
df['GpuBrand'] = df['Gpu'].apply(Gpu_feature)
df.drop(columns=['Gpu'], inplace=True)

df.to_csv('Clean_laptop_data.csv')
print("The data Preprocessing has finshed succefully")