from math import exp
import pandas as pd
import numpy as np
import random
import pandas_datareader as pdr
import datetime as dt 
from functools import lru_cache
import time
import pickle




    

start_time = time.time() 
# Global variables
frequency = 'year' # Set frequency either to months, quarter or year
n = 10**4 # number of insurance contracts

min_age = 18 # minimal age of policy holder
max_age = 60 # maximal age of policy holder

min_start_date = 2005 # min initial year of insurance contracts
max_start_date = 2010 # max initial year of insurance contracts 
min_end_date = 2015 # min end year of insurance contracts
max_end_date = 2020 # max end year of insurance contracts

min_period = '2005-01-01' # start of observation period
max_period = '2015-01-01' # end of observation period

kpi_risk_weight = 0.6 # benchmark: kpi_risk_weight = 0.6 => 60% long-term rate and 40% short-term rate

# Create data frame
df = pd.DataFrame()

# To process the chosen frequency
def choose_frequency(freq):
    if freq.lower() == 'months':
        return 'MS', 12
    elif freq.lower() == 'quarter':
        return 'QS', 3
    elif freq.lower() == 'year':
        return 'YS', 1
    
# Create Pol IDs
def get_pol_ids(df):
    df['pol id'] = pd.DataFrame({'pol_id': range(n)})  

# Create start and end dates of the insurance contracts
def get_start_end_dates(df):
    start_dates = [pd.Timestamp(year=random.randint(min_start_date, max_start_date), month=random.randint(1, 12), day=1) for _ in range(n)] # Generate random start dates
    end_dates = [pd.Timestamp(year=random.randint(min_end_date, max_end_date), month=random.randint(1, 12), day=1) for _ in range(n)] # Generate random start dates
    df['start date'] = pd.DataFrame({'start_date': start_dates})
    df['end date'] = pd.DataFrame({'end_date': end_dates})
    df['start period'] = df['start date'].clip(lower=pd.to_datetime(min_period), inplace=False)    
    df['end period'] = df['end date'].clip(upper=pd.to_datetime(max_period), inplace=False)    

# Create discrete time frame between start_end and end_dates of insurance contracts
def get_time_steps(df):
    df['time step'] = df.apply(lambda row: pd.date_range(start=row['start period'], end=row['end period'], freq=choose_frequency(frequency)[0]), axis=1)   
    
# Create the age of the insured person over the course of the insurance contract
def get_date_of_births(df):
    dob = [pd.Timestamp(year=random.randint(pd.to_datetime(min_period).year-max_age, pd.to_datetime(min_period).year-min_age), month=random.randint(1, 12), day=1) for _ in range(n)] # Generate random date of births
    df['date of birth'] = pd.DataFrame({'date_of_birth': dob})
    
# Function to compute current age of the insured person
@lru_cache(maxsize=None)
def current_age(dob, date):        
    return date.year - dob.year - ((date.month,date.day) < (dob.month,dob.day))

# Create current age for all contracts per time step
#def get_ages(df):
#    df['age'] = df.apply(lambda row: current_age(row['date of birth'], row['time step']), axis=1)


# Create current age for all contracts per time step  
def get_ages(df):  
    df['age'] = (df['time step'].dt.year - df['date of birth'].dt.year) - ((df['time step'].dt.month < df['date of birth'].dt.month) | ((df['time step'].dt.month == df['date of birth'].dt.month) & (df['time step'].dt.day < df['date of birth'].dt.day)))  


# Probability distribution for the single premium 
def log_normal_dist(mu, sigma):
    return np.random.lognormal(mean=mu, sigma=sigma)

# Create single premiums all contracts 
def get_single_premiums(df, mu=9, sigma=1):
    single_premiums = np.round(np.random.lognormal(mean=mu, sigma=sigma, size=n), 0) #[round(log_normal_dist(mu, sigma), 2) for _ in range(n)] # Generate random start dates
    df['single premium'] = pd.DataFrame({'single_premium': single_premiums})

# Create sex for all contracts, choices are ['m','f']
def get_sexes(df):
    sex=np.random.choice(['m','f'], size=n)
    df['sex'] = pd.DataFrame({'sex': sex})
    
# Create  Occupation class for all contracts, choices are ['OC_1','OC_2','OC_3']
def get_Occupationclass(df):
    Occupation_class=np.random.choice(['OC_1','OC_2','OC_3'], size=n)
    df['Occupation_class'] = pd.DataFrame({'Occupation_class': Occupation_class})    
    
# Create Distribution channels for all contracts, choices are ['DC_1','DC_2','DC_3']
def get_Distribution_channel(df):
    Distribution_channel=np.random.choice(['DC_1','DC_2','DC_3'], size=n)
    df['Distribution_channel'] = pd.DataFrame({'Distribution_channel': Distribution_channel})      

# Function to compute the pol duration 
def pol_duration(start, end):  
    duration = (end.dt.year - start.dt.year) + ((end.dt.month - start.dt.month) / 12)  
    return duration.round(2)  
  
def get_pol_durations(df):  
    df['pol duration'] = pol_duration(df['start date'], df['end date'])  

 # Create current completed contract years for all contracts per time step   
def completed_contract_years(start, date):  
    years = (date.dt.year - start.dt.year) + ((date.dt.month - start.dt.month) / 12) - ((date.dt.day < start.dt.day) / 30)  
    return years.round(2)  
  
def get_completed_contract_years(df):  
    df['completed contract years'] = completed_contract_years(df['start date'], df['time step']) 
#### Computation of lapse probability ####

def kpi_function(short_term_rate, long_term_rate):        
    performance = kpi_risk_weight * long_term_rate * np.random.uniform(low=0.7, high=1.1, size=len(short_term_rate)) + (1 - kpi_risk_weight) * short_term_rate * np.random.uniform(low=0.7, high=1.1, size=len(long_term_rate))  
    return performance - (kpi_risk_weight * long_term_rate + (1 - kpi_risk_weight) * short_term_rate)  
  
def get_kpi(df):  
    df['kpi'] = kpi_function(df['TB3MS'], df['GS10']) 
 
 
def weight_factor(age, sex, Occupation_class, inflation_rate, single_premium, premium_quantile_10, premium_quantile_90, kpi):  
    factor = (150 - age) / 100 * (0.95 + 0.1 * (sex == 'm')) * (1 + 0.1 * (inflation_rate > 2.0) + 0.4 * (inflation_rate > 5.0)) * \
             (1 * (Occupation_class == 'OC_1') + 1.2 * (Occupation_class == 'OC_2') + 1.5 * (Occupation_class == 'OC_3')) * \
             (1 - 0.2 * (single_premium > premium_quantile_90) + 0.3 * (single_premium < premium_quantile_10)) * \
             (1 + 0.5 * (kpi < -5) + 0.2 * ((-5 <= kpi) & (kpi < -2)) - 0.2 * ((2 <= kpi) & (kpi < 5)) - 0.5 * (kpi >= 5))  
    return factor  
 
  
#def get_weight_factor(df):      
#    premium_quantile_10=df['single premium'].quantile(0.10)  
#    premium_quantile_90=df['single premium'].quantile(0.90)  
#    df['weight factor'] = weight_factor(df['age'], df['sex'], df['Occupation_class'], df['CPIAUCSL'], df['single premium'], premium_quantile_10, premium_quantile_90, df['kpi'])  



#lapse base_function_1
def lapse_base_function_1(year):
    return  np.exp(-(1.5*year-2)**2/2+2.5)+ 3
#lapse base_function_2
def lapse_base_function_2(year):
    return  np.exp (-((year-2.3)**2)/4+2)+3
#lapse base_function_3
def lapse_base_function_3(year):
    return  np.exp (-((year-2.3)**2)/100+2)+3-1/(year+0.3)

# Distribution channel lapse function  

def lapse_function(year, distribution_channel, weight_factor):  
    base_func_dc_1 = lapse_base_function_1(year)  
    base_func_dc_2 = lapse_base_function_2(year)  
    base_func_dc_3 = lapse_base_function_3(year)  
  
    lapse_prob = np.where(distribution_channel == 'DC_1', base_func_dc_1 * weight_factor,  
                          np.where(distribution_channel == 'DC_2', base_func_dc_2 * weight_factor,  
                                   base_func_dc_3 * weight_factor))  
  
    return np.round(lapse_prob, 3) 

# Create lapse probability
def get_lapse_probability(df):  
    premium_quantile_10 = df['single premium'].quantile(0.10)  
    premium_quantile_90 = df['single premium'].quantile(0.90)  
    weight_col = weight_factor(df['age'], df['sex'], df['Occupation_class'], df['CPIAUCSL'], df['single premium'], premium_quantile_10, premium_quantile_90, df['kpi'])  
    df['lapse probability'] = lapse_function(df['completed contract years'], df['Distribution_channel'], weight_col)   

# Lapse status function
def lapse_status_function(lapse_probability):  
    threshold = np.random.uniform(low=0.8, high=90, size=len(lapse_probability))  
    return np.where(lapse_probability / choose_frequency(frequency)[1] > threshold, 1, 0) 

# Get lapse status per time step for all contracts 
def get_lapse_status(df):
    df['lapse status'] = lapse_status_function(df['lapse probability']) 
    df['first lapse'] = df.groupby('pol id')['lapse status'].cummax()
    df['second lapse'] = df.groupby('pol id')['first lapse'].cumsum()    

# Remove all contract lines after contract has lapsed
def remove_lines(df):
    df = df[df['second lapse'] <= 1]
    return df    

# Read in external data for a given start and end date
def external_data(identifier, min_period, max_period):
    if identifier == 'CPIAUCSL':
        cpi_data = pdr.get_data_fred(identifier, start=pd.to_datetime(min_period) - dt.timedelta(days=366), end=pd.to_datetime(max_period))            
        ir_data = round(((cpi_data / cpi_data.shift(12) - 1) * 100),2)[12:]
        return ir_data.reset_index()
    else:
        data = round(pdr.get_data_fred(identifier, start=pd.to_datetime(min_period), end=pd.to_datetime(max_period)),2)
        return data.reset_index()

# Combine all data
def get_all_data(df):
    # Static raw data columns
    get_pol_ids(df)
    get_single_premiums(df)
    get_sexes(df)
    get_Occupationclass(df)
    get_Distribution_channel(df)
    get_start_end_dates(df)    
    get_pol_durations(df)
    # Dynamic raw data columns    
    get_time_steps(df)          
    df = df.explode('time step')         
    get_date_of_births(df)
    get_ages(df)
    get_completed_contract_years(df)       
    # External raw data  
    fred_identifiers = ['CPIAUCSL', 'TB3MS', 'GS10']
    for identifier in fred_identifiers: 
        df = pd.merge(df, external_data(identifier, min_period, max_period), how='left', left_on='time step', right_on='DATE').drop('DATE', axis=1)
    # Generate KPI
    get_kpi(df)   
    # Generate weight factor
   # get_weight_factor(df)   
    # Generate lapse probabilities
    get_lapse_probability(df)    
    # Generate lapse status
    get_lapse_status(df)    
    # Drop unnessesary columns
    df = df.drop(['start date', 'end date','start period','end period', 'pol duration', 'date of birth'], axis=1)    
    return df

# Generate the data
df = get_all_data(df)

# Display the DataFrame
#print(df[df['pol id'] == n-1])    

# Remove all lines after contracts have lapsed
df = remove_lines(df)
df = df.drop(['first lapse', 'second lapse'], axis=1)    

# Export the dataframe to a CSV file
with open('dataframe.pkl', 'wb') as f:  
    pickle.dump(df, f)  

#df.to_csv('output_eu.csv', sep=';', decimal=',', index=False)
#df.to_csv('output_us.csv', sep=',', decimal='.', index=False)

# Generate a statistical summary 
print(df.describe())

# Percentage of lapses
lapse_percentage = (df['lapse status'].sum() / n) * 100
print("The percentage is {:.2f}%".format(lapse_percentage))

# Record end time  
end_time = time.time()  
  
# Calculate elapsed time  
elapsed_time = end_time - start_time  
  
# Print elapsed time  
print(f"Elapsed time: {elapsed_time:.2f} seconds")  

df.to_csv('Downloads/Mock_Data.csv')