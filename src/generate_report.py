# code for generate_report.py
import pandas as pd
import os
from datetime import datetime

def apply_error_colors(val):
    """
    Applies color to the prediction error column based on its value.
    This function is used with pandas.DataFrame.style.
    """
    if pd.isna(val):
        return ''
    abs_val = abs(val)
    if abs_val < 5:
        color = 'background-color: rgba(16, 185, 129, 0.2); color: #10b981;' 
    elif abs_val < 20:
        color = 'background-color: rgba(245, 158, 11, 0.2); color: #f59e0b;' 
    else:
        color = 'background-color: rgba(239, 68, 68, 0.2); color: #ef4444;' 
    return color


def generate_html_report(df: pd.DataFrame, output_path: str, title: str):
    """
    Generates a stylish HTML report from a pandas DataFrame and saves it.

    Args:
        df (pd.DataFrame): The DataFrame containing the rocket data.
        output_path (str): The path to save the generated HTML file.
        title (str): The title to display in the report.
    """
    # Create the output directory if it doesn't exist.
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Get the current year dynamically
    current_year = datetime.now().year

    # Apply the color styling to the DataFrame before converting to HTML.
    styled_df = df.style.applymap(apply_error_colors, subset=['prediction_error_pct'])
    
    # Convert the styled DataFrame to HTML.
    html_table = styled_df.to_html(classes='table-auto w-full text-left', index=False)
    
    # Define the HTML content with the enhanced styling
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{title} - Mach24Orbitals</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;700&family=Exo+2:wght@300;400;500;600&display=swap');
            
            :root {{
                --primary: #0ea5e9;
                --primary-dark: #0369a1;
                --secondary: #8b5cf6;
                --accent: #ec4899;
                --dark: #0f172a;
                --darker: #020617;
                --light: #f1f5f9;
                --success: #10b981;
                --warning: #f59e0b;
                --danger: #ef4444;
            }}
            
            body {{
                font-family: 'Exo 2', sans-serif;
                background: linear-gradient(135deg, var(--darker) 0%, var(--dark) 100%);
                color: var(--light);
                min-height: 100vh;
                padding: 2rem;
                background-attachment: fixed;
            }}
            
            .container {{
                max-width: 90rem;
                margin: 0 auto;
            }}
            
            .card {{
                background: linear-gradient(145deg, #1e293b 0%, #334155 100%);
                border-radius: 1.5rem;
                padding: 2.5rem;
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3), 
                            0 5px 10px rgba(0, 0, 0, 0.2),
                            inset 0 -3px 0 rgba(0, 0, 0, 0.2);
                border: 1px solid rgba(255, 255, 255, 0.1);
                position: relative;
                overflow: hidden;
            }}
            
            .card::before {{
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 5px;
                background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
            }}
            
            .title {{
                font-family: 'Orbitron', sans-serif;
                font-size: 2.5rem;
                font-weight: 700;
                margin-bottom: 1.5rem;
                text-align: center;
                background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
                -webkit-background-clip: text;
                background-clip: text;
                color: transparent;
                text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
                position: relative;
                display: inline-block;
                width: 100%;
            }}
            
            .title::after {{
                content: '';
                position: absolute;
                bottom: -10px;
                left: 50%;
                transform: translateX(-50%);
                width: 100px;
                height: 3px;
                background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
                border-radius: 3px;
            }}
            
            .company-name {{
                display: block;
                font-size: 1.2rem;
                color: var(--primary);
                margin-top: 0.5rem;
                font-weight: 400;
                letter-spacing: 2px;
            }}
            
            .legend {{
                display: flex;
                justify-content: center;
                flex-wrap: wrap;
                gap: 1.5rem;
                margin-bottom: 2rem;
                padding: 1rem;
                background: rgba(30, 41, 59, 0.7);
                border-radius: 0.75rem;
                border: 1px solid rgba(255, 255, 255, 0.1);
            }}
            
            .legend-item {{
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }}
            
            .indicator {{
                width: 20px;
                height: 20px;
                border-radius: 50%;
                flex-shrink: 0;
            }}
            
            .indicator.success {{ background-color: var(--success); }}
            .indicator.warning {{ background-color: var(--warning); }}
            .indicator.danger {{ background-color: var(--danger); }}
            
            .table-container {{
                overflow-x: auto;
                border-radius: 0.75rem;
                margin-top: 1.5rem;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            }}
            
            table {{
                width: 100%;
                border-collapse: separate;
                border-spacing: 0;
                background: rgba(30, 41, 59, 0.7);
                border-radius: 0.75rem;
                overflow: hidden;
            }}
            
            th {{
                background: linear-gradient(90deg, var(--primary-dark) 0%, var(--primary) 100%);
                color: white;
                padding: 1rem;
                text-align: left;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                font-size: 0.875rem;
            }}
            
            th:first-child {{
                border-top-left-radius: 0.75rem;
            }}
            
            th:last-child {{
                border-top-right-radius: 0.75rem;
            }}
            
            td {{
                padding: 1.2rem 1rem;
                border-bottom: 1px solid rgba(255, 255, 255, 0.05);
                font-weight: 400;
            }}
            
            tr:last-child td {{
                border-bottom: none;
            }}
            
            tr:hover {{
                background: rgba(56, 71, 95, 0.4);
            }}
            
            .rocket-name {{
                font-weight: 600;
                color: var(--primary);
            }}
            
            .error-cell {{
                font-weight: 600;
                border-radius: 4px;
                padding: 0.25rem 0.5rem;
                display: inline-block;
            }}
            
            .error-low {{
                background-color: rgba(16, 185, 129, 0.2);
                color: var(--success);
            }}
            
            .error-medium {{
                background-color: rgba(245, 158, 11, 0.2);
                color: var(--warning);
            }}
            
            .error-high {{
                background-color: rgba(239, 68, 68, 0.2);
                color: var(--danger);
            }}
            
            .mach24-row {{
                background: linear-gradient(90deg, rgba(14, 165, 233, 0.15) 0%, rgba(139, 92, 246, 0.15) 100%) !important;
                border: 1px solid rgba(139, 92, 246, 0.3);
                font-weight: 600;
            }}
            
            .mach24-row td:first-child {{
                border-top-left-radius: 8px;
                border-bottom-left-radius: 8px;
            }}
            
            .mach24-row td:last-child {{
                border-top-right-radius: 8px;
                border-bottom-right-radius: 8px;
            }}
            
            .footer {{
                margin-top: 2rem;
                text-align: center;
                font-size: 0.875rem;
                color: #64748b;
            }}
            
            @media (max-width: 768px) {{
                body {{
                    padding: 1rem;
                }}
                
                .card {{
                    padding: 1.5rem;
                }}
                
                .title {{
                    font-size: 1.8rem;
                }}
                
                .legend {{
                    flex-direction: column;
                    gap: 0.75rem;
                    align-items: center;
                }}
                
                th, td {{
                    padding: 0.75rem 0.5rem;
                    font-size: 0.8rem;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="card">
                <h1 class="title">{title}
                    <span class="company-name">MACH24ORBITALS</span>
                </h1>
                
                <div class="legend">
                    <div class="legend-item">
                        <div class="indicator success"></div>
                        <span>Error < 5%</span>
                    </div>
                    <div class="legend-item">
                        <div class="indicator warning"></div>
                        <span>Error < 20%</span>
                    </div>
                    <div class="legend-item">
                        <div class="indicator danger"></div>
                        <span>Error > 20%</span>
                    </div>
                </div>
                
                <div class="table-container">
                    {html_table}
                </div>
                
                <div class="footer">
                    <p>Data analyzed and presented by Mach24Orbitals &copy; {current_year}</p>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    with open(output_path, 'w') as f:
        f.write(html_content)
    print(f"HTML report saved to {os.path.abspath(output_path)}")

# The following lines are for demonstration and allow this file to be run directly if needed.
if __name__ == "__main__":
    print("This module is designed to be imported. Please run predict.py instead.")